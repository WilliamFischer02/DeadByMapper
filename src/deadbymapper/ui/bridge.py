"""QObject view-model between the App and QML.

Performance rules
    * One signal per property group, emitted ONLY when the value changed - so QML Repeaters do not
      rebuild delegates every frame.
    * Fast-moving data (player pose) refreshes at 30 Hz; QML smooths it with short animations.
    * Slow data (map geometry, generators, chips) is compared and only re-emitted on change.
"""

from __future__ import annotations

import dataclasses
import itertools
import logging
import math
import threading
import time
from pathlib import Path
from typing import Any

from PySide6.QtCore import Property, QObject, QTimer, QUrl, Signal, Slot

from ..app import TEST_MAP_ID, App, AppSnapshot
from ..config.paths import overlays_dir
from ..core.events import (
    MatchState,
    PlayerStatus,
    PoseStatus,
    Role,
    UserFix,
    UserHeadingFix,
    UserMapOverride,
    UserMarkGenerator,
    UserTrialControl,
)
from ..learning.readiness import Readiness, ReadinessInput, readiness
from ..learning.view import LearnView, MapProgress, map_progress, training_pace
from ..localization.route_bend import KNOT_KINDS, pins_from
from ..world.map_model import MapData
from . import around as ar
from .pane_window import PANE_SIZE_STEPS, snap_pane_size
from .playback import (
    FrameStore,
    PlaybackData,
    PlaybackLoader,
    TrialPlayer,
    bent_check,
    cursor_at,
    exit_from,
    make_frame_provider,
    outline_of,
    placement_check,
    playback_view,
    step_target,
)
from .quality import checkpoints_of, quality_view

log = logging.getLogger(__name__)

# Sensor chips in reading order (left to right, top to bottom on the dashboard). Keys are the
# ``Service.name`` strings. "Demo" only appears in demo mode; "Map data" is always appended last.
CHIP_LABELS: list[tuple[str, str]] = [
    ("gamelink.process", "Process"),
    ("gamelink.window", "Window"),
    ("gamelink.log", "Log"),
    ("input.raw", "Input"),
    ("capture.wgc", "Capture"),
    ("audio.heartbeat", "Audio"),
    ("demo", "Demo"),
    ("ticker", "Clock"),
]
# Internal plumbing: no chip while healthy, a chip only when it fails (the user can do nothing about it
# otherwise, and a healthy clock is noise).
QUIET_UNLESS_FAILING = frozenset({"ticker"})
# Sensors that are switched off BY DESIGN on some installs: no tile at all while "disabled" (the game
# encrypts its log, so the log sensor stands down and the screen is read instead).
HIDDEN_WHEN_DISABLED = frozenset({"gamelink.log"})
# Plain-language detail for services that report "ok" without one.
OK_DETAIL = {
    "gamelink.log": "Following the game log",
    "input.raw": "Keyboard + mouse, read-only",
    "capture.wgc": "Capturing the game window",
    "audio.heartbeat": "Listening for the heartbeat",
    "demo": "Simulated survivor on the Test Arena",
    "ticker": "Running",
}
MAP_STATUS_DETAIL = {
    "synthetic": "test layout",
    "verified": "verified layout",
    "partial": "partial layout",
    "stub": "no layout yet",
}
TEST_GROUP = "TEST"
# Player-facing words for ids that come from the game link (never show raw ids).
PLATFORM_LABEL = {"steam": "Steam", "epic": "Epic Games", "msstore": "Microsoft Store", "simulated": "Simulated"}
DISPLAY_LABEL = {
    "fullscreen": "Exclusive fullscreen",
    "windowed_fullscreen": "Windowed fullscreen",
    "windowed": "Windowed",
}


# Pane see-through range. Below 40 % the header text loses contrast over bright scenes (QA composites
# over real game frames); 100 % is the old solid card.
PANE_OPACITY_MIN = 0.4
PANE_OPACITY_MAX = 1.0
SETTINGS_SAVE_DELAY_MS = 600  # slider drags write settings.json once, after the hand stops
ROUTE_POINTS = 360  # post-match route: enough for a smooth polyline, cheap for the scene graph
MODE_BY_STATE = {
    MatchState.LOADING: "loading",
    MatchState.IN_MATCH: "match",
    MatchState.POST_MATCH: "review",
}


# When the pane is shown (settings.ui.pane_mode) and how (settings.ui.pane_window).
PANE_MODES = ("auto", "on", "off")
PANE_WINDOWS = ("overlay", "window")
# Map detail (settings.ui.map_callouts / map_tiles): which callout labels the map carries.
MAP_CALLOUTS = ("clock", "zones", "off")
AUTO_PANE_MODES = frozenset({"loading", "match", "review"})  # "auto": loading screen -> scoreboard
# Mouse turn rate the player may type in (degrees of camera yaw per mouse count). Outside this the
# number is a typo: 0.001 deg = 360 000 counts per turn, 2 deg = 180 counts per turn.
DPC_MIN = 0.001
DPC_MAX = 2.0
ROUTES_LIMIT = 60  # every trial so far (24 on 2026-12-15, 1.4 s on a worker); 20 hid the oldest ones
# Footage budget (settings.learn.keep_media_gb) offered on the Learning page. Older trials keep what was
# learned from them; only their video and sound go (learning/digest.prune_media, after the next digest).
FOOTAGE_GB = (10.0, 20.0, 30.0, 50.0)
# F9 / F10 / F8: how long the pane confirms a press ("Generator noted"), long enough for one glance.
MARK_FLASH_S = 2.0
BEAT_LOW = 0.45  # the heartbeat meter's low between beats


def beat_at(t_ms: float, bpm: float) -> float:
    """The beat at ``t_ms``: one per 60 / bpm s, 110 ms at full, then down to BEAT_LOW (OutCubic); 0.05 steps."""
    period = 60000.0 / max(bpm, 30.0)
    ph = t_ms % period
    if ph < 110.0:
        return 1.0
    u = min(1.0, (ph - 110.0) / max(220.0, period - 110.0))
    return round((1.0 - (1.0 - BEAT_LOW) * (1.0 - (1.0 - u) ** 3)) * 20.0) / 20.0


AROUND_FADE_S = 0.3  # the "around you" view's fade-out (250 ms in QML) and a little: its content stays that long
DISCOVERED_KINDS = ("generator", "exit_gate", "chest", "totem", "hook", "pallet", "vault", "basement")
# What the player did at a place (PlaceObserved, match_model._on_place): a pallet they dropped, a vault (a window
# OR a fallen pallet - never drawn or called a pallet), the basement's stairs. Never snapped onto a map spot.
PLACE_KINDS = ("pallet", "vault", "basement")
# The basement is an AREA, never a point: its stairs are up to ~15 m back along the route from where the
# BASEMENT TIME line put it (docs/research/2026-12-15/2_pallets_stairs_basement.md, 1.3 and 5).
BASEMENT_AREA_M = 15.0
# A find this close to one of the map's own generator / gate spots IS that object: it is drawn on the
# spot (one marker, not two side by side), and a gate takes the spot's wall orientation.
SNAP_GEN_M = 5.0
SNAP_GATE_M = 8.0
# Statuses whose pose carries a placement of the route on the map. SEARCHING is the ESTIMATE: the best
# placement so far, shown from the first generator on (the player asked for it, 2026-11-10). What was
# found and the recent route are drawn through it and move with it when it is corrected.
MAPPED_STATUSES = (PoseStatus.LOCKED, PoseStatus.CONVERGING, PoseStatus.LOST, PoseStatus.SEARCHING)


# The pane's key strip (lowest row): one cell per app key that has a glyph (MarkGlyph). There is no pallet
# key - pallets are noticed by themselves.
PANE_KEY_KINDS = ("floor_change", "minimap", "note", "generator", "exit_gate")


def pane_keys(hotkeys: dict[int, str]) -> list[dict[str, str]]:
    """The live keymap's own keys as strip cells, in key order: a rebound key moves, a removed one goes."""
    from ..input.keymap import VK_NAME

    return [
        {"key": VK_NAME.get(vk, f"0x{vk:02X}"), "kind": kind}
        for vk, kind in sorted(hotkeys.items())
        if kind in PANE_KEY_KINDS
    ]


def clamp_opacity(v: float) -> float:
    if not math.isfinite(v):
        return PANE_OPACITY_MAX
    return round(min(max(float(v), PANE_OPACITY_MIN), PANE_OPACITY_MAX), 2)


def norm_pane_mode(v: Any) -> str:
    return v if v in PANE_MODES else "auto"


def norm_pane_window(v: Any) -> str:
    return v if v in PANE_WINDOWS else "overlay"


def norm_map_callouts(v: Any) -> str:
    return v if v in MAP_CALLOUTS else "clock"


MAP_VIEWS = ("2d", "3d")


def norm_map_view(v: Any) -> str:
    return v if v in MAP_VIEWS else "3d"


def pane_visible(pane_mode: str, mode: str, *, dismissed: bool = False) -> bool:
    """Is the minimap pane shown? "on"/"off" are the player's word; "auto" follows the trial."""
    if pane_mode == "on":
        return True
    if pane_mode == "off":
        return False
    return mode in AUTO_PANE_MODES and not dismissed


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


def readiness_dict(r: Readiness) -> dict[str, Any]:
    return {
        "score": round(r.score, 3),
        "stage": r.stage,
        "level": r.level,
        "limit": r.limit,
        "left": r.left,
        "basis": r.basis,
    }


def map_training(maps: list[MapData], progress: tuple[MapProgress, ...], turn_rough: bool) -> dict[str, Any]:
    """Per map id, how well trained it is (learning/readiness.py): from what the knowledge base holds about
    it, its map data (outline, floors, checked in game) and how settled the turn rate is."""
    by_id = {p.map_id: p for p in progress}
    pace = training_pace(progress)
    out: dict[str, Any] = {}
    for m in maps:
        has_outline = m.status != "stub"
        verified = m.status == "verified" or (bool(m.floors) and all(f.verified for f in m.floors))
        p = by_id.get(m.id)
        base = p.basis if p is not None and p.basis is not None else ReadinessInput(map_id=m.id)
        inp = dataclasses.replace(
            base,
            has_outline=has_outline and (base.has_outline or p is None),
            multi_floor=m.is_multi_floor or base.multi_floor,
            verified=verified,
            turn_rough=turn_rough,
        )
        out[m.id] = readiness_dict(readiness(inp, pace))
    return out


def route_to_map(rx: float, ry: float, pose: Any) -> tuple[float, float] | None:
    """A point in the trial's ROUTE frame -> map metres through the current pose hypothesis
    (world = R(psi) @ (p_rel - rel_xy) + (x, y), clockwise in the y-down frame). None when the pose
    has no placement (breadcrumb, no fix yet) - then nothing is drawn on the map. An ESTIMATE (status
    SEARCHING) is a placement: it is drawn, labelled as an estimate, and corrected as the trial goes on."""
    if (
        pose is None
        or pose.relative
        or pose.psi_deg is None
        or pose.rel_xy is None
        or pose.status not in MAPPED_STATUSES
        or getattr(pose, "display", "") in ("area", "none")  # an area is not a place (review 8)
    ):
        return None
    px, py = _f(pose.x, float("nan")), _f(pose.y, float("nan"))
    psi = _f(pose.psi_deg, float("nan"))
    if not (math.isfinite(px) and math.isfinite(py) and math.isfinite(psi)):
        return None
    c, s = math.cos(math.radians(psi)), math.sin(math.radians(psi))
    dx, dy = _f(rx) - _f(pose.rel_xy[0]), _f(ry) - _f(pose.rel_xy[1])
    return (c * dx - s * dy + px, s * dx + c * dy + py)


def regions_view(pose: Any) -> list[dict[str, float]]:
    """The soft regions of an "area" pose (round 4, localization/display.py), heaviest first:
    {x, y, r (metres), w (smoothed mass)}. Empty for every other pose."""
    if pose is None or getattr(pose, "display", "") != "area":
        return []
    out = []
    for reg in getattr(pose, "regions", ()) or ():
        x, y, r, w = (_f(v, float("nan")) for v in reg)
        if math.isfinite(x) and math.isfinite(y) and math.isfinite(r) and r > 0:
            out.append({"x": round(x, 2), "y": round(y, 2), "r": round(r, 1), "w": _f(w, 0.0, 3)})
    return out


def _snap(x: float, y: float, spots: Any, radius: float) -> Any:
    best, best_d = None, radius
    for sp in spots or ():
        if getattr(sp, "state", "") == "not_spawned":
            continue
        d = math.hypot(_f(sp.x) - x, _f(sp.y) - y)
        if d <= best_d:
            best, best_d = sp, d
    return best


def discovered_view(items: Any, pose: Any, gens: Any = (), gates: Any = ()) -> dict[str, Any]:
    """What the player found this trial, for the pane. ``frame``: "map" = mapped through the pose
    (drawn on the map), "route" = route coordinates (drawn in the breadcrumb view), "none" = cannot
    be placed yet (a mapped trial without a fix: never draw a guessed spot). On the map, a find next
    to one of the map's generator / gate spots is drawn ON that spot (``gens`` / ``gates``: the
    match's GenView / GateView); ``facing`` is the gate's wall orientation, -1 when unknown."""
    # ``i``: the find's index in the snapshot (what is drawn vs. noted only, ``noted_view``). A mark made
    # before the route had any position (``located`` False) has no place to be drawn at.
    indexed = [
        (n, d)
        for n, d in enumerate(items or ())
        if getattr(d, "kind", "") in DISCOVERED_KINDS and getattr(d, "located", True)
    ]
    items = [d for _n, d in indexed]
    index = {id(d): n for n, d in indexed}
    if not items:
        return {"frame": "none", "items": []}
    if pose is not None and pose.relative:
        frame = "route"
        pts = [(_f(d.rx), _f(d.ry)) for d in items]
    else:
        # a find is drawn where it was PINNED (match_model.DiscoveredView); only one that has no pin
        # yet goes through the current pose
        mapped = [
            (_f(d.mx), _f(d.my))
            if getattr(d, "mx", None) is not None and getattr(d, "my", None) is not None
            else route_to_map(d.rx, d.ry, pose)
            for d in items
        ]
        # (one found before the trial had any placement, and still without one, is simply not drawn)
        placed = [(d, p) for d, p in zip(items, mapped, strict=True) if p is not None]
        if pose is None or not placed:
            return {"frame": "none", "items": []}
        frame = "map"
        items = [d for d, _p in placed]
        pts = [p for _d, p in placed]
    out = []
    for d, (px, py) in zip(items, pts, strict=True):
        x, y, facing = px, py, -1.0
        # Pinned under a mere estimate (or not pinned at all): the spot is approximate. It is drawn
        # dimmed and never snapped onto one of the map's own spots - a guess must not look exact.
        # (a find without a pin is drawn through the pose of the moment: as good as that pose)
        pinned = getattr(d, "mx", None) is not None and getattr(d, "my", None) is not None
        quality = int(getattr(d, "pin", 0) or 0) if pinned else (2 if pose.status == PoseStatus.LOCKED else 1)
        # the basement is never a spot: up to ~15 m off by nature, so it is approximate in every frame
        approx = (frame == "map" and quality < 2) or d.kind == "basement"
        if not approx and frame == "map" and d.kind == "generator":
            spot = _snap(px, py, gens, SNAP_GEN_M)
            if spot is not None:
                x, y = _f(spot.x), _f(spot.y)
        elif not approx and frame == "map" and d.kind == "exit_gate":
            spot = _snap(px, py, gates, SNAP_GATE_M)
            if spot is not None:
                x, y, facing = _f(spot.x), _f(spot.y), _f(getattr(spot, "facing_deg", None), -1.0)
        item = {
            "kind": d.kind,
            "x": round(x, 1),
            "y": round(y, 1),
            "state": str(d.state),
            "visits": _i(d.visits),
            "facing": facing,
            "approx": approx,
            "i": index[id(d)],
        }
        if d.kind == "basement":
            item["r"] = BASEMENT_AREA_M  # metres: drawn as an area of this radius, never a marker
        out.append(item)
    # what the player did at places lies UNDER the objectives (quieter: a trial can hold 15+ vaults); the
    # basement area under everything, then vaults, then pallets
    order = {"basement": 0, "vault": 1, "pallet": 2}
    out.sort(key=lambda it: order.get(it["kind"], 3))
    return {"frame": frame, "items": out}


# what the pane's "noted" tally counts: generators and gates first; dropped pallets after them (the owner's
# "which pallets along my route are already down" - nothing is drawn on most real trials yet). A vault spot is
# not counted (a window or a pallet: 15+ a trial), nor the basement (an area, not a thing to count).
NOTED_KINDS = ("generator", "exit_gate", "pallet")


def drawn_finds(view: dict[str, Any], has_map: bool) -> set[int]:
    """Indices of the finds the pane DRAWS for ``view`` (discovered_view): on the map (frame "map"), or
    in the breadcrumb view, which only exists on a map without geometry. A route-frame find on a map WITH
    geometry (no fix yet) is not drawn anywhere: a guessed spot would read as knowledge."""
    frame = view.get("frame", "none")
    if frame == "map" or (frame == "route" and not has_map):
        return {int(it["i"]) for it in view.get("items", ()) if "i" in it}
    return set()


def noted_view(items: Any, drawn: set[int]) -> dict[str, int]:
    """The pane's tally: generators and exit gates found or marked this trial that are NOT drawn (no
    position earned yet, or no position at all). It never says where they are."""
    out = dict.fromkeys(NOTED_KINDS, 0)
    for n, d in enumerate(items or ()):
        kind = getattr(d, "kind", "")
        if kind in out and n not in drawn:
            out[kind] += 1
    return out


def mark_where(items: Any, find: int, drawn: set[int], frame: str) -> str:
    """Where the find a hotkey mark went to is shown, for the confirmation: "map" (drawn on the map),
    "route" (in the breadcrumb view), "later" (noted; drawn once the position is known), "unknown" (made
    before the route had any position: it will never be placed), "" (a note, or nothing to say)."""
    items = tuple(items or ())
    if find < 0 or find >= len(items):
        return ""
    if not getattr(items[find], "located", True):
        return "unknown"
    if find in drawn:
        return "map" if frame == "map" else "route"
    return "later"


def _point_in_polygon(x: float, y: float, poly: list[tuple[float, float]]) -> bool:
    """Even-odd rule."""
    inside = False
    n = len(poly)
    for i in range(n):
        x1, y1 = poly[i]
        x2, y2 = poly[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def clip_to_polygon(
    a: tuple[float, float], b: tuple[float, float], poly: list[tuple[float, float]]
) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    """The parts of segment a-b that lie inside ``poly`` (any simple polygon, concave too)."""
    if len(poly) < 3:
        return [(a, b)]
    (ax, ay), (bx, by) = a, b
    dx, dy = bx - ax, by - ay
    ts = [0.0, 1.0]
    n = len(poly)
    for i in range(n):
        (px, py), (qx, qy) = poly[i], poly[(i + 1) % n]
        ex, ey = qx - px, qy - py
        den = dx * ey - dy * ex
        if abs(den) < 1e-12:
            continue
        t = ((px - ax) * ey - (py - ay) * ex) / den
        u = ((px - ax) * dy - (py - ay) * dx) / den
        if 0.0 < t < 1.0 and -1e-9 <= u <= 1.0 + 1e-9:
            ts.append(t)
    ts.sort()
    out: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for t0, t1 in itertools.pairwise(ts):
        if t1 - t0 < 1e-9:
            continue
        tm = (t0 + t1) / 2
        if not _point_in_polygon(ax + tm * dx, ay + tm * dy, poly):
            continue
        p0 = (ax + t0 * dx, ay + t0 * dy)
        p1 = (ax + t1 * dx, ay + t1 * dy)
        if out and out[-1][1] == p0:
            out[-1] = (out[-1][0], p1)  # one line, not two pieces that meet
        else:
            out.append((p0, p1))
    return out


def _labels(items: Any) -> list[dict[str, Any]]:
    out = []
    for lab in items or ():
        x, y = _f(lab.pos_m[0], float("nan")), _f(lab.pos_m[1], float("nan"))
        if math.isfinite(x) and math.isfinite(y) and str(lab.text).strip():
            out.append({"t": str(lab.text).strip(), "x": round(x, 2), "y": round(y, 2)})
    return out


# Keypad zones: 7 8 9 / 4 5 6 / 1 2 3 -> (column, row), row 0 at the top of the map.
KEYPAD = {str(d): ((d - 1) % 3, 2 - (d - 1) // 3) for d in range(1, 10)}


def zone_dividers(
    zones: list[dict[str, Any]], w: float, h: float, outline: list[tuple[float, float]]
) -> list[dict[str, float]]:
    """The two vertical and two horizontal lines between the 3 x 3 keypad zones, clipped to the map
    outline. Placed halfway between the zone labels' columns / rows (the labels are the data); where a
    column or row has no label, at the thirds of the map box."""
    if w <= 0 or h <= 0:
        return []
    cols: dict[int, list[float]] = {}
    rows: dict[int, list[float]] = {}
    for z in zones:
        cr = KEYPAD.get(z["t"])
        if cr is not None:
            cols.setdefault(cr[0], []).append(z["x"])
            rows.setdefault(cr[1], []).append(z["y"])

    def cuts(centres: dict[int, list[float]], size: float) -> list[float]:
        mean = {k: sum(v) / len(v) for k, v in centres.items()}
        out = []
        for i in (0, 1):
            if i in mean and i + 1 in mean and mean[i] < mean[i + 1]:
                out.append((mean[i] + mean[i + 1]) / 2)
            else:
                out.append(size * (i + 1) / 3)
        return out

    poly = outline or [(0.0, 0.0), (w, 0.0), (w, h), (0.0, h)]
    segs = []
    for x in cuts(cols, w):
        segs += clip_to_polygon((x, 0.0), (x, h), poly)
    for y in cuts(rows, h):
        segs += clip_to_polygon((0.0, y), (w, y), poly)
    return [{"x1": round(p[0], 2), "y1": round(p[1], 2), "x2": round(q[0], 2), "y2": round(q[1], 2)} for p, q in segs]


# Tile-grid squares drawn as REFERENCE (one published arrangement): which carry a letter.
TILE_REF_KINDS = "MSmL"
TILE_LETTERS = "MS"


def _merge_runs(edges: dict[float, list[tuple[float, float]]]) -> list[tuple[float, float, float]]:
    out = []
    for at, runs in edges.items():
        runs.sort()
        cur = list(runs[0])
        for a, b in runs[1:]:
            if abs(a - cur[1]) < 1e-9:
                cur[1] = b
            else:
                out.append((at, cur[0], cur[1]))
                cur = [a, b]
        out.append((at, cur[0], cur[1]))
    return out


def tile_view(grid: Any) -> dict[str, Any]:
    """The tile grid for MapCanvas: the lattice origin and cell, and the reference squares (main building,
    shack, maze tiles, landmarks) as OUTLINES of each connected group of cells - a dashed square around
    a 2 x 2 block, not four little squares - with a label spot on the group's most central cell."""
    if grid is None:
        return {}
    cell = _f(grid.cell_m, 8.0)
    x0, y0 = _f(grid.origin_m[0]), _f(grid.origin_m[1])
    rows = [str(r) for r in grid.rows]
    nr, nc = len(rows), len(rows[0]) if rows else 0
    seen: set[tuple[int, int]] = set()
    refs = []
    for r in range(nr):
        for c in range(nc):
            ch = rows[r][c]
            if ch not in TILE_REF_KINDS or (r, c) in seen:
                continue
            group, todo = set(), [(r, c)]
            seen.add((r, c))
            while todo:  # 4-connected cells of the same kind
                cr, cc = todo.pop()
                group.add((cr, cc))
                for nr_, nc_ in ((cr - 1, cc), (cr + 1, cc), (cr, cc - 1), (cr, cc + 1)):
                    if 0 <= nr_ < nr and 0 <= nc_ < nc and (nr_, nc_) not in seen and rows[nr_][nc_] == ch:
                        seen.add((nr_, nc_))
                        todo.append((nr_, nc_))
            hor: dict[float, list[tuple[float, float]]] = {}
            ver: dict[float, list[tuple[float, float]]] = {}
            for cr, cc in group:
                if (cr - 1, cc) not in group:
                    hor.setdefault(cr, []).append((cc, cc + 1))
                if (cr + 1, cc) not in group:
                    hor.setdefault(cr + 1, []).append((cc, cc + 1))
                if (cr, cc - 1) not in group:
                    ver.setdefault(cc, []).append((cr, cr + 1))
                if (cr, cc + 1) not in group:
                    ver.setdefault(cc + 1, []).append((cr, cr + 1))
            segs = [
                {"x1": x0 + a * cell, "y1": y0 + at * cell, "x2": x0 + b * cell, "y2": y0 + at * cell}
                for at, a, b in _merge_runs(hor)
            ] + [
                {"x1": x0 + at * cell, "y1": y0 + a * cell, "x2": x0 + at * cell, "y2": y0 + b * cell}
                for at, a, b in _merge_runs(ver)
            ]
            mr = sum(g[0] for g in group) / len(group)
            mc = sum(g[1] for g in group) / len(group)
            lr, lc = min(group, key=lambda g: ((g[0] - mr) ** 2 + (g[1] - mc) ** 2, g))
            refs.append(
                {
                    "k": ch,
                    "letter": ch if ch in TILE_LETTERS else "",
                    "segs": [{k: round(v, 2) for k, v in s.items()} for s in segs],
                    "x": round(x0 + (lc + 0.5) * cell, 2),
                    "y": round(y0 + (lr + 0.5) * cell, 2),
                }
            )
    return {"cell": cell, "x0": x0, "y0": y0, "rows": rows, "refs": refs, "verified": bool(grid.verified)}


# A layout-diagram structure and the tile grid's squares are two readings of the same published
# arrangement, about a metre apart: drawn together they double every dashed line. The grid wins.
_GRID_KIND_OF = {"main_building": "M", "killer_shack": "S", "tile": "m"}


def _drawn_by_grid(s: Any, grid_kinds: set[str]) -> bool:
    return (not s.fixed) and s.id.startswith("layout_") and _GRID_KIND_OF.get(s.type, "") in grid_kinds


EMPTY_MAP_VIEW: dict[str, Any] = {
    "id": "",
    "name": "",
    "realm": "",
    "status": "",
    "multiFloor": False,
    "w": 0.0,
    "h": 0.0,
    "bounds": [],
    "structures": [],
    "clock": [],
    "zones": [],
    "words": [],
    "zoneLines": [],
    "calloutsVerified": False,
    "tiles": {},
}


def map_view(mp: MapData | None) -> dict[str, Any]:
    """Map geometry for MapCanvas (ground floor only), with the detail layer drawn from numbers: clock
    and keypad-zone callouts, callout words, the tile grid (lattice + reference squares) and structure
    labels. Which of them is drawn is the player's choice (settings.ui.map_callouts / map_tiles)."""
    if mp is None:
        return dict(EMPTY_MAP_VIEW)
    w, h = _f(mp.width_m), _f(mp.height_m)
    outline = [(_f(x), _f(y)) for x, y in (mp.bounds_polygon_m or [])]
    co = mp.callouts
    zones = _labels(co.zones) if co is not None else []
    grid_kinds = set("".join(mp.tile_grid.rows)) if mp.tile_grid is not None else set()
    return {
        "id": mp.id,
        "name": mp.name,
        "realm": mp.realm,
        "status": mp.status,
        # two floors in one frame: an area at most (localizer.MULTI_FLOOR_AREA_ONLY), never zoomed on
        "multiFloor": bool(mp.is_multi_floor),
        "w": w,
        "h": h,
        "bounds": [{"x": x, "y": y} for x, y in outline],
        "structures": [
            {
                "type": s.type,
                "solid": bool(s.solid),
                # False = a structure whose spot varies from trial to trial (the layout diagrams'
                # main building / shack / maze tiles): the LIVE pane draws it only as REFERENCE (dashed,
                # dim, no fill) and only under the tiles switch - one possible layout must not look like
                # this trial's (review 5; the owner asked for care here).
                "fixed": bool(s.fixed),
                "ref": not s.fixed,
                "name": s.name or "",
                "label": (s.label or "").strip(),
                "points": [{"x": _f(x), "y": _f(y)} for x, y in s.polygon_m],
            }
            for s in mp.structures
            if s.floor == "ground" and not _drawn_by_grid(s, grid_kinds)
        ],
        "clock": _labels(co.clock) if co is not None else [],
        "zones": zones,
        "words": _labels(co.words) if co is not None else [],
        "zoneLines": zone_dividers(zones, w, h, outline) if zones else [],
        "calloutsVerified": bool(co.verified) if co is not None else False,
        "tiles": tile_view(mp.tile_grid),
    }


def confidence_word(c: float) -> str:
    """How much to trust an automatic route placement, in words (never a percentage)."""
    c = _f(c)
    return "fairly sure" if c >= 0.7 else "a rough guess" if c >= 0.4 else "a wild guess"


def when_label(unix: float | None, now: float | None = None) -> str:
    if unix is None or not math.isfinite(_f(unix, float("nan"))):
        return "Earlier"
    from datetime import datetime, timedelta

    t = datetime.fromtimestamp(float(unix))
    n = datetime.fromtimestamp(now) if now is not None else datetime.now()
    hm = f"{t.hour:02d}:{t.minute:02d}"
    if t.date() == n.date():
        return f"Today {hm}"
    if t.date() == (n - timedelta(days=1)).date():
        return f"Yesterday {hm}"
    return f"{t.strftime('%b')} {t.day}, {hm}"


class RoutesJob:
    """Background work for the Routes page (file I/O, re-learning) and its hand-over to the Qt thread.

    Deliberately NOT part of the bridge: a worker thread must never hold a reference to a QObject. If
    it held the last one, the bridge and its QTimers would be destroyed on the worker thread when the
    job ends - an access violation in the next event-loop pass. Workers hold this plain object; the
    bridge polls ``take()`` from its refresh timer."""

    def __init__(self, knowledge: Any, registry: Any) -> None:
        self.knowledge = knowledge
        self.registry = registry
        self._lock = threading.Lock()
        self._result: dict[str, Any] | None = None
        self._busy = False
        self._one_at_a_time = threading.Lock()
        self._acting = 0  # placements being saved (and their map re-learned) right now

    @property
    def saving(self) -> bool:
        with self._lock:
            return self._acting > 0

    def begin(self, *, is_action: bool) -> bool:
        """Claim the job. False = a plain refresh is already on its way (nothing to start)."""
        with self._lock:
            if self._busy and not is_action:
                return False
            self._busy = True
            if is_action:
                self._acting += 1
            return True

    def take(self) -> dict[str, Any] | None:
        with self._lock:
            result, self._result = self._result, None
            return result

    def _map(self, map_id: str) -> MapData | None:
        try:
            return self.registry.get(map_id) if map_id and map_id in self.registry else None
        except Exception:
            return None

    def _reviews(self, r: Any) -> dict[str, Any]:
        """What the digest found out about the stretches between the generators the player moved."""
        out: dict[str, Any] = {"reviews": [], "reviewPending": False}
        if len(getattr(r, "pins", ()) or ()) < 2:
            return out
        try:
            from ..learning.learners.leg_footage import footage_pending
            from ..learning.learners.leg_review import leg_reviews, leg_reviews_pending

            looking = footage_pending(self.knowledge, r.session, r.trial)
            out["reviews"] = review_lines(leg_reviews(self.knowledge, r.session, r.trial), footage_pending=looking)
            out["reviewPending"] = leg_reviews_pending(self.knowledge, r.session, r.trial)
        except Exception:  # never the route list's problem
            log.exception("could not read why %s#%s was off", r.session, r.trial)
        return out

    def run(self, action: Any) -> None:
        detail = ""
        if action is not None:
            try:
                with self._one_at_a_time:  # two saves at once: the later re-learn must see both placements
                    action()
            except (ImportError, AttributeError, NotImplementedError):
                detail = "Placing routes arrives with the next update."
            except Exception:
                log.exception("could not save the route placement")
                detail = "Could not save that placement - try again."
        try:
            from ..learning import placement

            routes = placement.trial_routes(self.knowledge, self.registry, limit=ROUTES_LIMIT)
            items = [{**route_view(r, self._map(r.map_id)), **self._reviews(r)} for r in routes]
            result: dict[str, Any] = {
                "state": "ready",
                "items": items,
                "waiting": sum(1 for r in items if r["state"] == "waiting"),
                "detail": detail,
                # what the routes have taught per map, read after the action: the answer to "did saving help?"
                "progress": {p.map_id: p.line() for p in map_progress(self.knowledge.section("map_layout"))},
            }
        except (ImportError, AttributeError, NotImplementedError):
            # the map-learning backend is not in this build: an honest empty page, not an error
            result = {"state": "unavailable", "items": [], "waiting": 0, "detail": detail}
        except Exception:
            log.exception("could not list the trial routes")
            result = {"state": "error", "items": [], "waiting": 0, "detail": "Could not read the recorded trials."}
        with self._lock:
            self._result = result
            self._busy = False
            if action is not None:
                self._acting = max(0, self._acting - 1)


def review_lines(legs: list[dict[str, Any]], *, footage_pending: bool = False) -> list[dict[str, Any]]:
    """The checked stretches for the page: trial seconds of both ends, cause, one sentence - and what the footage of
    the stretch added to it (``footage``), or that it is still to be looked at (``look``)."""
    from ..learning.learners.leg_footage import wants_picture

    return [
        {
            "t0": _f(g.get("t0")),
            "t1": _f(g.get("t1")),
            "cause": str(g.get("cause", "")),
            "text": str(g.get("text", "")),
            "footage": str(g.get("picture_text") or ""),
            "look": footage_pending and wants_picture(g),
        }
        for g in legs
    ]


def route_view(r: Any, mp: MapData | None, *, now: float | None = None) -> dict[str, Any]:
    """One TrialRoute for the Routes page: words for the list, points for the placer, and where the
    route starts: the player's placement, else the automatic suggestion, else centred on the map."""
    pts = [(_f(x), _f(y)) for x, y in (r.route or ())]
    cx = sum(p[0] for p in pts) / len(pts) if pts else 0.0
    cy = sum(p[1] for p in pts) / len(pts) if pts else 0.0
    w, h = (_f(mp.width_m), _f(mp.height_m)) if mp is not None else (0.0, 0.0)
    if r.placed is not None:
        start, origin = tuple(_f(v) for v in r.placed), "placed"
    elif r.suggestion is not None:
        start, origin = tuple(_f(v) for v in r.suggestion), "suggestion"
    else:
        start, origin = (w / 2 - cx, h / 2 - cy, 0.0), "centre"
    state = "placed" if r.placed is not None else "auto" if r.auto_placed else "waiting"
    dur = max(0, _i(round(_f(r.duration_s))))
    return {
        "key": f"{r.session}#{_i(r.trial)}",
        "session": str(r.session),
        "trial": _i(r.trial),
        "mapId": str(r.map_id),
        "mapName": mp.name if mp is not None else "Unknown map",
        "when": when_label(r.started_unix, now),
        "length": f"{_i(round(_f(r.length_m)))} m",
        "duration": f"{dur // 60}:{dur % 60:02d}",
        "state": state,
        "stateLabel": {"placed": "Placed by you", "auto": "Placed automatically", "waiting": "Waiting"}[state],
        "route": [{"x": round(x, 2), "y": round(y, 2)} for x, y in pts],
        "centroid": {"x": round(cx, 2), "y": round(cy, 2)},
        "stops": [
            {"x": round(_f(s.x), 2), "y": round(_f(s.y), 2), "what": str(s.what), "seconds": round(_f(s.seconds), 1)}
            for s in (r.stops or ())
        ],
        "start": {
            "x0": round(start[0], 2),
            "y0": round(start[1], 2),
            "psi": round(start[2] % 360.0, 1),
            "scale": round(_f(r.scale, 1.0), 3) if r.placed is not None else 1.0,
            "pins": [p.to_json() for p in r.pins] if r.placed is not None else [],  # stops moved one by one
        },
        # the bent line on the map, drawn until the timed route is loaded (the bend needs its times)
        "onMap": [{"x": x, "y": y} for x, y in (r.on_map or ())],
        "lostPins": _i(r.lost_pins),  # moved stops the route has no stop for any more
        "dpc": _f(r.dpc) if r.dpc else 0.0,
        "origin": origin,
        "confidence": round(min(max(_f(r.suggestion_confidence), 0.0), 1.0), 2),
        "confidenceWord": confidence_word(r.suggestion_confidence) if r.suggestion is not None else "",
    }


def overlay_view(mp: MapData | None, folder: Path) -> dict[str, Any]:
    """What MapCanvas needs to draw the player's own reference image under the vector layer.

    Empty when the map has no overlay or the file is not in the overlays folder (silently: the
    image is personal and optional). Only the FILE NAME from the map data is used, so map JSON can
    never point the UI outside the overlays folder.
    """
    ov = getattr(mp, "overlay", None) if mp is not None else None
    if ov is None:
        return {}
    name = Path(str(ov.image)).name
    path = folder / name
    if not name or not path.is_file():
        return {}
    a, b, c, d, e, f = (float(v) for v in ov.px_to_m)
    if not all(math.isfinite(v) for v in (a, b, c, d, e, f)) or abs(a * e - b * d) < 1e-12:
        return {}  # degenerate affine: nothing sensible to draw
    return {
        "mapId": mp.id if mp is not None else "",
        "url": QUrl.fromLocalFile(str(path)).toString(),
        "a": a,
        "b": b,
        "c": c,
        "d": d,
        "e": e,
        "f": f,
        "opacity": min(max(float(ov.opacity), 0.0), 1.0),
        "calibrated": bool(getattr(ov, "calibrated", True)),
        "source": str(getattr(ov, "source", None) or ""),
    }


def learn_view_dict(lv: LearnView) -> dict[str, Any]:
    return {
        "enabled": lv.enabled,
        "recording": lv.recording,
        "paused": lv.paused,  # "" | "disk": learn mode is on and nothing is being kept
        "freeGb": round(lv.free_gb, 1),
        "needGb": round(lv.need_gb, 1),
        "session": lv.session,
        "recordedMin": round(lv.recorded_min, 1),
        "mediaGb": round(lv.media_gb, 2),
        "digested": lv.sessions_digested,
        "pending": lv.sessions_pending,
        "trials": lv.trials_learned,
        "digestState": lv.digest_state,
        "auto": lv.auto,  # False: recordings are not learned from by themselves
        "digestDetail": lv.digest_detail,
        "topics": [
            {
                "key": t.key,
                "title": t.title,
                "detail": t.detail,
                "level": round(min(max(t.level, 0.0), 1.0), 3),
                "trend": round(t.trend, 3),
            }
            for t in lv.topics
        ],
        "lastGain": list(lv.last_gain),
    }


def activity_view(mode: str, *, app_mode: str, game_running: bool, learn: LearnView, saving: bool) -> dict[str, Any]:
    """What the app is doing right now, in one title and one line (top right of every dashboard page).

    ``kind``: live_learning | live | learning | saving | problem | ready | idle | demo. ``busy`` = do not
    close the window now. Closing is never destructive (a stopped digest is picked up by the next
    start), but the recording in work is then begun again - the player should know before, not after."""
    n = learn.sessions_pending
    left = f"{n} recording{'' if n == 1 else 's'} to go" if n > 0 else ""

    def view(kind: str, title: str, detail: str, busy: bool) -> dict[str, Any]:
        return {"kind": kind, "title": title, "detail": detail, "busy": busy}

    if app_mode == "demo":
        return view("demo", "Demo", "A simulated trial, nothing is learned", False)
    if mode in ("loading", "match"):
        if learn.enabled and not learn.paused:
            return view("live_learning", "In a trial, recording", "It learns from this trial afterwards", True)
        why = "Learn mode is paused: the drive is too full" if learn.enabled else "Learn mode is off: not recorded"
        return view("live", "In a trial", why, True)
    if saving:
        return view("saving", "Saving your route", "Updating what is known of this map", True)
    if learn.digest_state == "digesting":
        return view(
            "learning", "Learning from your trials", f"{left or 'Putting it together'} · keep the app open", True
        )
    if learn.digest_state == "error":
        return view("problem", "Learning stopped", "See the Learning page", False)
    if n > 0 and not learn.auto:  # nothing will start by itself: never "keep the app open" for good
        return view("idle", "Idle", f"{left}, automatic learning is off", False)
    if n > 0:
        return view("learning", "About to learn", f"{left} · keep the app open", True)
    if game_running:
        return view("ready", "Ready", "The game is open, waiting for a trial", False)
    return view("idle", "Idle", "Nothing running, safe to close", False)


def _realm_key(realm: str) -> str:
    return realm.removeprefix("The ").casefold()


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


def _squash3d() -> float:
    from .map3d.live import SQUASH

    return round(SQUASH, 6)


def _symbol_m() -> float:
    from .map3d.live import SYMBOL_M

    return float(SYMBOL_M)


# "around you" (ui/around.py): nothing to draw (out of a trial, LOCKED, or the player chose the map)
EMPTY_AROUND: dict[str, Any] = {
    "seg": 0,
    "cause": "",
    "before": {"n": 0, "text": ""},
    "faded": 0,
    "finds": [],
    "trail": [],
}

EMPTY_MAP3D: dict[str, Any] = {
    "on": False,
    "id": "",
    "base": [],
    "objects": [],
    "walls": [],
    "inset": [],
    "wallsAt": "",
    "zReserve": 0.0,
    "squash": 1.0,
    "zk": 0.0,
    "genTop": 0.0,
    "symbolM": 0.0,
    "models": [],
    "floors": [],
}
GEN_PERCEIVED = ("spawned", "completed", "regressing")
GATE_PERCEIVED = ("found", "opened")


def map3d_dot(pose: Any) -> bool:
    """The 2-D pane draws a LOCKED dot for this pose, so the 3-D map may build on it (a roof cut, walls at map
    position): the display is a dot (or ungoverned) and the pose is LOCKED. An estimate (a dot labelled as one), an
    area, nothing: no - walls placed through a guess would look like a fact."""
    if pose is None or pose.relative:
        return False
    disp = getattr(pose, "display", "") or ""
    return disp in ("dot", "") and pose.status == PoseStatus.LOCKED


def map3d_spots(gens: list[dict[str, Any]], gates: list[dict[str, Any]]) -> list[Any]:
    """bridge.gens / bridge.gates -> 3-D spots: perceived this trial (worked on / seen) or learned from the player's
    trials (``learned_*`` ids, confidence from their spread); an authored candidate stays a 2-D hollow diamond."""
    from .map3d.live import Spot, spot_conf

    out = []
    for g in gens:
        st = str(g.get("state", ""))
        if st == "not_spawned":
            continue
        src = "perceived" if st in GEN_PERCEIVED else "learned" if str(g.get("id", "")).startswith("learned_") else ""
        if src:
            out.append(
                Spot(str(g["id"]), "generator", _f(g["x"]), _f(g["y"]), src, spot_conf(_f(g.get("sigma"), 4.0)), st)
            )
    for e in gates:
        st = str(e.get("state", ""))
        src = "perceived" if st in GATE_PERCEIVED else "learned" if str(e.get("id", "")).startswith("learned_") else ""
        if src:
            out.append(
                Spot(str(e["id"]), "exit_gate", _f(e["x"]), _f(e["y"]), src, 1.0, st, facing=_f(e.get("facing"), -1.0))
            )
    return out


def map3d_finds(items: list[dict[str, Any]]) -> list[Any]:
    """bridge.discovered items (already only the ones with a pin) -> 3-D finds."""
    from .map3d.live import Find

    return [
        Find(
            str(it.get("id", i)),
            str(it.get("kind", "")),
            round(_f(it.get("x")), 1),
            round(_f(it.get("y")), 1),
            bool(it.get("approx")),
            _f(it.get("facing"), -1.0),
        )
        for i, it in enumerate(items)
        if it.get("x") is not None and it.get("y") is not None
    ]


def _inside(p: tuple[float, float], poly: Any) -> bool:
    from .map3d.scene import point_in_polygon

    return point_in_polygon(p, poly)


class AppBridge(QObject):
    modeChanged = Signal()
    linkChanged = Signal()
    chipsChanged = Signal()
    mapChanged = Signal()
    gensChanged = Signal()
    gatesChanged = Signal()
    playerChanged = Signal()
    trailChanged = Signal()
    crumbsChanged = Signal()
    hypothesesChanged = Signal()
    regionsChanged = Signal()
    map3dChanged = Signal()
    map3dAtChanged = Signal()
    terrorChanged = Signal()
    hudChanged = Signal()
    libraryChanged = Signal()
    uiChanged = Signal()
    quittingChanged = Signal()
    underlayChanged = Signal()
    learnChanged = Signal()
    activityChanged = Signal()
    paneOpacityChanged = Signal()
    paneSizeChanged = Signal()  # settings.ui.pane_size (overlay size step)
    paneChanged = Signal()  # paneMode / paneWindow / paneVisible
    dashboardChanged = Signal()
    calibrationChanged = Signal()
    discoveredChanged = Signal()
    notedChanged = Signal()
    routesChanged = Signal()
    mapDetailChanged = Signal()  # mapCallouts / mapTiles
    # watching a trial back (Routes page): the loaded trial, the playhead, play state, frame, cursor
    playbackChanged = Signal()
    playPosChanged = Signal()
    playStateChanged = Signal()  # playing / playSpeed / playAllowed
    playFrameChanged = Signal()
    playCursorChanged = Signal()
    keepMediaChanged = Signal()
    qualityChanged = Signal()
    aroundChanged = Signal()
    aroundAtChanged = Signal()
    aroundOnChanged = Signal()
    aroundLinkedChanged = Signal()
    heartBeatChanged = Signal()
    aroundHeadChanged = Signal()
    aroundArrowsChanged = Signal()
    aroundReviewChanged = Signal()

    def __init__(self, app: App, *, refresh_hz: float = 30.0) -> None:
        super().__init__()
        self._app = app
        ui = app.settings.ui
        self._pane_mode = norm_pane_mode(ui.pane_mode)
        self._pane_window = norm_pane_window(ui.pane_window)
        self._map_callouts = norm_map_callouts(ui.map_callouts)
        self._map_tiles = bool(ui.map_tiles)
        # Zoom on lock (docs/UI_DESIGN.md "Zoom on lock"): on by default, saved in `ui.lock_zoom`.
        self._lock_zoom = bool(ui.lock_zoom)
        # 2-D or 3-D map (docs/UI_DESIGN.md "3-D map"), saved in `ui.map_view`; anything else is 3-D (the default).
        self._map_view = norm_map_view(ui.map_view)
        # What the pane centres on while not LOCKED (docs/UI_DESIGN.md "Around you"), saved in `ui.pane_center`.
        self._pane_center = ar.norm_center(getattr(ui, "pane_center", "you"))
        self._around_switch = ar.AroundSwitch()
        self._around_radius: float | None = None
        self._around_models: dict[str, list] = {}
        self._around_split: tuple[int, float] = (0, -1.0)  # (segment, walked at the end of its last closed piece)
        self._around_drawn: set[int] | None = None  # indices of the finds the "around you" view draws (None: off)
        self._around_chunks: tuple[object, tuple[list, float]] = (None, ([], -1.0))  # trail pieces, cached by key
        self._around_off_at: float | None = None  # when the view went off (its content stays through the fade-out)
        self._around_linked_key: object = None  # the match model's linked_trails the view was built from
        self._around_review_key: object = None  # ... and what the review route was built from
        self._map3d_keys: dict[str, Any] = {}
        self._observed: Any = None
        self._map_cache: tuple[Any, dict[str, Any]] = (None, map_view(None))
        self._dismissed = False  # window mode closed by the player: hidden until the next trial
        # The in-game key's wish for NOW (True shown / False hidden / None: follow the mode). Never
        # saved and forgotten when a trial starts or ends: a key press must not switch the minimap off
        # for good (2026-11-10: the owner played six trials without it after one F7).
        self._key_show: bool | None = None
        self._dash_forced = False  # the player started the app again during a trial: dashboard up
        self._pane_visible = False
        self._pane_toggles_seen = app.snapshot().pane_toggles  # in-game minimap key: act on NEW presses only
        self._prev_mode = "idle"
        self._routes = RoutesJob(app.knowledge, app.registry)
        self._digest_ran = False
        # Watching a trial back: plain objects only (workers never hold this QObject). The decoder runs
        # only while the Routes page is visible, a trial is loaded and no trial is being played.
        self.frame_store = FrameStore()
        self._trial_player = TrialPlayer(self.frame_store)
        self._pb_loader = PlaybackLoader(app.knowledge)
        self._pb_key = ""
        self._pb_data: PlaybackData | None = None
        self._pb_path_t: Any = None
        self._pb_active = False  # the Routes page is on screen
        self._play_pos = 0.0
        self._playing = False
        self._play_speed = 1.0
        self._play_frame = 0
        self._play_allowed = True
        self._pb_wanted: tuple[str, int] | None = None  # a trial asked for while watching back was not allowed
        self._frame_provider = False
        self._check_geo: dict[str, Any] = {}
        self._keep_media = _f(app.settings.learn.keep_media_gb, 10.0)
        self._s: dict[str, Any] = {
            "mode": "idle",
            "link": {},
            "chips": [],
            "map": {},
            "gens": [],
            "gates": [],
            "player": {},
            "trail": [],
            "crumbs": [],
            "hyp": [],
            "regions": [],
            "map3d": dict(EMPTY_MAP3D),
            "map3dAt": {},
            "around": dict(EMPTY_AROUND),
            "aroundAt": {},
            "aroundOn": False,
            "aroundLinked": [],
            "heartBeat": 1.0,
            "aroundHead": [],
            "aroundArrows": [],
            "aroundReview": {},
            "terror": {},
            "hud": {},
            "library": {},
            "underlay": {},
            "learn": {},
            "activity": {},
            "calibration": {},
            "discovered": {"frame": "none", "items": []},
            "quality": quality_view(
                mode="idle",
                player={},
                map_status="",
                map_known=False,
                multi_floor=False,
                checkpoints=0,
                last_checkpoint_ns=0,
                now_ns=0,
            ),
            "noted": dict.fromkeys(NOTED_KINDS, 0),
            "routes": {"state": "idle", "items": [], "waiting": 0, "detail": ""},
            "playback": {"state": "none", "key": ""},
            "playCursor": {},
        }
        self._click_through = app.mode != "demo" and app.settings.ui.click_through
        self._ct = False  # effective click-through (see _update_click_through)
        self._pane_opacity = clamp_opacity(app.settings.ui.pane_opacity)
        self._pane_size = snap_pane_size(app.settings.ui.pane_size)
        self._save_timer = QTimer(self)
        self._save_timer.setSingleShot(True)
        self._save_timer.setInterval(SETTINGS_SAVE_DELAY_MS)
        self._save_timer.timeout.connect(self._save_settings)
        self._last_elapsed = 0
        self._route_key: tuple[int, float] = (-1, -1.0)
        self._route: list[dict[str, float]] = []
        self._cue_key: tuple[str, int] | None = None
        self._cue_seq = 0
        # hotkey marks: confirm only presses made while this bridge runs (never one from before it)
        self._mark_seen = app.snapshot().match.mark_seq
        self._mark_until = 0.0
        self._drawn: set[int] = set()
        self._underlay_map = "\0"  # map id the underlay was last resolved for (never a real id)
        self._pickable_maps = self._pickable()  # the registry is static for the app's lifetime
        self._tick = 0
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.refresh)
        self._timer.start(int(1000 / refresh_hz))
        self.refresh()
        if app.mode != "demo":
            self.refreshRoutes()  # the Routes page and its rail badge (file I/O: off the Qt thread)

    # ------------------------------------------------------------------ refresh
    def _set(self, key: str, value: Any, signal: Signal) -> None:  # type: ignore[valid-type]
        if self._s.get(key) != value:
            self._s[key] = value
            signal.emit()  # type: ignore[attr-defined]

    @Slot()
    def refresh(self) -> None:
        snap = self._app.snapshot()
        self._tick += 1
        m = snap.match
        mode = MODE_BY_STATE.get(m.match_state, "idle")
        prev, self._prev_mode = self._prev_mode, mode
        if mode in ("loading", "match") and prev not in ("loading", "match"):
            self._dismissed = False  # a new trial: a pane closed last time comes back
            self._key_show = None  # ... and so does one hidden with the key
        if mode == "idle" and prev != "idle":
            self._key_show = None  # back in the menus: a pane shown with the key for that trial goes
        if mode != prev:
            # In the log on purpose: without it nobody can tell afterwards why the pane was up or the
            # dashboard hidden (2026-11-10). Menu <-> lobby flapping is all "idle": a few lines a trial.
            log.info("ui mode: %s -> %s (minimap %s)", prev, mode, self._pane_mode)
        if mode == "idle" and prev != "idle" and self._dash_forced:
            self._dash_forced = False  # back in the menus the dashboard shows anyway
            self.dashboardChanged.emit()
        if mode == "idle" and prev != "idle" and self._app.mode != "demo":
            self.refreshRoutes()  # back in the menus: the trial just played may be placeable now
        self._set("mode", mode, self.modeChanged)
        self._update_pane_visible()
        presses = snap.pane_toggles - self._pane_toggles_seen
        if presses:  # the in-game minimap key, counted on the bus thread, applied here on the Qt thread
            self._pane_toggles_seen = snap.pane_toggles
            if presses % 2:  # two presses inside one tick cancel out
                self.togglePane()
        self._update_click_through()
        self._set("learn", learn_view_dict(snap.learn), self.learnChanged)
        self._set(
            "activity",
            activity_view(
                mode,
                app_mode=snap.mode,
                game_running=snap.game_running,
                learn=snap.learn,
                saving=self._routes.saving,
            ),
            self.activityChanged,
        )
        self._set("calibration", calibration_view_dict(snap.calibration), self.calibrationChanged)
        routes = self._routes.take()
        if routes is not None:
            self._check_geo.clear()  # the placement check reads the routes' stops
            self._set("routes", routes, self.routesChanged)
        self._poll_playback(mode)
        self._refresh_after_digest(snap.learn.digest_state)
        self._set("link", self._link(snap), self.linkChanged)
        self._set("chips", self._chips(snap), self.chipsChanged)
        self._set("map", self._map(snap), self.mapChanged)
        self._set(
            "gens",
            [
                {
                    "id": g.id,
                    "x": _f(g.x),
                    "y": _f(g.y),
                    "state": g.state,
                    "sigma": _f(g.sigma_m, -1.0),
                    "fixed": bool(g.fixed),
                    "rank": _i(g.recommended_rank or 0),
                }
                for g in m.gens
            ],
            self.gensChanged,
        )
        self._set(
            "gates",
            [
                {
                    "id": g.id,
                    "x": _f(g.x),
                    "y": _f(g.y),
                    "state": g.state,
                    "facing": _f(g.facing_deg, -1.0),
                }
                for g in m.gates
            ],
            self.gatesChanged,
        )
        self._set("player", self._player(snap), self.playerChanged)
        self._set("regions", regions_view(m.pose), self.regionsChanged)
        self._refresh_around(snap, mode)
        if self._map_view == "3d":
            # the 3-D layers rebuild only when what they show changed (keys inside _map3d)
            if self._tick % 3 == 0 or self._s["map3d"].get("id") != (snap.match.map.id if snap.match.map else ""):
                self._set("map3d", self._map3d(snap, mode), self.map3dChanged)
            self._set("map3dAt", self._map3d_at(snap.match.pose), self.map3dAtChanged)
        elif self._s["map3d"].get("on"):
            self._map3d_keys = {}
            self._set("map3d", dict(EMPTY_MAP3D), self.map3dChanged)
        if self._tick % 3 == 0:
            self._set("quality", self._quality(snap), self.qualityChanged)
        new_mark = m.mark_seq != self._mark_seen
        if new_mark:
            self._mark_seen = m.mark_seq
            self._mark_until = time.monotonic() + MARK_FLASH_S
        if self._tick % 3 == 0 or new_mark:
            self._set("trail", self._route_view() if mode == "review" else self._trail(m), self.trailChanged)
            pose = m.pose
            if pose is not None and pose.relative:
                path = list(self._app.localizer.rel_path[-300:])  # slice copy: safe across threads (GIL)
                self._set("crumbs", [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in path], self.crumbsChanged)
            elif self._s["crumbs"]:
                self._set("crumbs", [], self.crumbsChanged)
            view = discovered_view(m.discovered, pose, m.gens, m.gates)
            self._set("discovered", view, self.discoveredChanged)
            self._drawn = drawn_finds(view, bool(self._s["map"].get("w")) and bool(self._s["map"].get("h")))
            noted: dict[str, Any] = {}
            if self._around_drawn is not None:
                # "around you": what it draws is drawn; the rest (earlier segments, faded) is counted - never placed
                self._drawn = self._around_drawn
                noted["word"] = ar.tally_word(m.discovered, self._drawn, _i(m.segment), m.segment_cause)
            self._set("noted", {**noted_view(m.discovered, self._drawn), **noted}, self.notedChanged)
        if self._tick % 6 == 0:
            p = m.pose
            hyp = []
            if p is not None and p.status in (PoseStatus.SEARCHING, PoseStatus.CONVERGING, PoseStatus.LOST):
                hyp = [
                    {"x": _r(x, 0.5), "y": _r(y, 0.5), "w": _f(w, 0.0, 2)}
                    for x, y, w in p.hypotheses[1:]
                    if _f(w) > 0.06 and _f(x, -1.0) != -1.0 and _f(y, -1.0) != -1.0
                ]
            self._set("hyp", hyp, self.hypothesesChanged)
        t = m.terror
        terror = (
            {
                "active": True,
                "tier": max(0, min(3, _i(t.tier))),
                "inner": _f(t.inner_m, 0.0, 2),
                "outer": _f(t.outer_m, 0.0, 2),
                "chase": bool(t.in_chase),
                "bpm": _f(t.bpm, 0.0, 1),
                "lullaby": bool(t.lullaby),
                # False: presence/intensity only - never show a distance in metres for it
                "calibrated": bool(getattr(t, "calibrated", False)),
            }
            if t is not None and _f(t.age_s, 99.0) < 3.0
            else {"active": False}
        )
        self._set("terror", terror, self.terrorChanged)
        # the heartbeat's beat, stepped at 10 Hz IN this refresh: it lands in the same frame as everything else the
        # tick changes, so the pane still repaints at most 30 times a second (a QML tween or timer would add its own)
        if self._tick % 3 == 0:
            bpm = _f(terror.get("bpm"), 0.0) if terror.get("active") and not terror.get("chase") else 0.0
            self._set("heartBeat", beat_at(time.monotonic() * 1000.0, bpm) if bpm > 0 else 1.0, self.heartBeatChanged)
        top = m.strategy.ranking[0] if m.strategy and m.strategy.ranking else None
        flashing = time.monotonic() < self._mark_until and m.match_state == MatchState.IN_MATCH
        if m.match_state == MatchState.IN_MATCH:
            self._last_elapsed = _i(_f(m.match_elapsed_s))  # kept after the trial for the "Last trial" card
        last = m.cues[-1] if m.cues else None
        if last is not None and (last.cue, last.ts_ns) != self._cue_key:
            self._cue_key = (last.cue, last.ts_ns)
            self._cue_seq += 1
        self._set(
            "hud",
            {
                "gensRemaining": _i(m.gens_remaining, -1) if m.gens_remaining is not None else -1,
                # False: counted down from 5 by trial sounds; the HUD counter has not confirmed it yet
                "gensConfirmed": bool(m.gens_counter_seen),
                "gatesPowered": bool(m.gates_powered),
                "survivorsLost": _i(m.survivors_lost),
                "outcome": m.outcome,
                "playerStatus": m.player_status.value if m.player_status != PlayerStatus.UNKNOWN else "",
                "lastCue": last.cue if last is not None else "",
                "cueSeq": self._cue_seq,
                "gensDone": sum(1 for g in m.gens if g.state == "completed"),
                "elapsed": self._last_elapsed,
                "next": top.gen_id if top else "",
                "nextReason": top.reasons[0] if top else "",
                "interaction": m.active_interaction.value if m.active_interaction else "",
                "calibrated": bool(snap.calibrated),
                "ambiguous": list(snap.ambiguous_maps),
                "trialManual": bool(m.manual_trial),
                "inTrial": m.match_state == MatchState.IN_MATCH,
                # the last F9 / F10 / F8 press, confirmed on the pane for MARK_FLASH_S ("" = nothing to show)
                "markSeq": _i(m.mark_seq),
                "markFlash": m.mark_kind if flashing else "",
                "markWhere": mark_where(m.discovered, m.mark_find, self._drawn, self._s["discovered"]["frame"])
                if flashing
                else "",
            },
            self.hudChanged,
        )
        map_id = m.map.id if m.map is not None else ""
        if self._tick % 30 == 1 or map_id != self._underlay_map:
            self._underlay_map = map_id
            # On a map change at once; otherwise once a second (the player may drop their reference
            # image into the overlays folder at any time). A missing file is silently no underlay.
            self._set("underlay", overlay_view(m.map, overlays_dir()), self.underlayChanged)
        if self._tick % 30 == 1:
            self._set("library", self._library(snap), self.libraryChanged)
        if self._tick % 900 == 0 and mode == "idle" and self._app.mode != "demo":
            self.refreshRoutes()  # the digest finishes in the background: new routes appear by themselves

    def _route_view(self) -> list[dict[str, float]]:
        """Post-match: the whole route of the trial (downsampled), not just the last 40 s."""
        path = self._app.model.full_path()
        key = (len(path), path[-1][0] if path else -1.0)
        if key != self._route_key:
            self._route_key = key
            step = max(1, math.ceil(len(path) / ROUTE_POINTS))
            pts = path[::step]
            if path and pts[-1] != path[-1]:
                pts.append(path[-1])
            self._route = [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for _t, x, y in pts] if len(pts) > 1 else []
        return self._route

    def _trail(self, m: Any) -> list[dict[str, float]]:
        """Recent route = the dead-reckoned breadcrumb mapped through the CURRENT hypothesis.
        Smooth by construction (no estimator jitter) and it snaps as a whole if the lock changes.
        Round 4: only where the pane may draw a dot (``display`` "dot", or "" from an ungoverned pose), and
        through ``Localizer.route_points`` - the route at the turn scale the estimate uses."""
        p = m.pose
        if p is None or p.relative or p.psi_deg is None or p.rel_xy is None or p.status not in MAPPED_STATUSES:
            return []
        if getattr(p, "display", "") in ("none", "area"):
            return []  # an area is not a place: no crisp line through one of its guesses
        route = getattr(self._app.localizer, "route_points", None)
        if callable(route):
            pts = route()
            if len(pts) >= 2:
                return [{"x": _f(x, 0.0, 2), "y": _f(y, 0.0, 2)} for x, y in pts]
        path = list(self._app.localizer.rel_path[-400:])  # ~40 s of movement at 10 Hz
        if len(path) < 2:
            return []
        psi = math.radians(_f(p.psi_deg))
        c, s = math.cos(psi), math.sin(psi)
        rx, ry = _f(p.rel_xy[0]), _f(p.rel_xy[1])
        px, py = _f(p.x, float("nan")), _f(p.y, float("nan"))
        if not (math.isfinite(px) and math.isfinite(py)):
            return []
        step = max(1, len(path) // 160)
        out = [
            {"x": _f(c * (x - rx) - s * (y - ry) + px, 0.0, 2), "y": _f(s * (x - rx) + c * (y - ry) + py, 0.0, 2)}
            for _t, x, y in path[::step]
        ]
        out.append({"x": round(px, 2), "y": round(py, 2)})
        return out

    def _link(self, snap: AppSnapshot) -> dict[str, Any]:
        w = snap.window
        return {
            "running": snap.game_running,
            "platform": snap.platform or "",
            "platformLabel": PLATFORM_LABEL.get(snap.platform or "", ""),
            "mode": snap.mode,
            "resolution": f"{w[2]}×{w[3]}" if w else "",
            "display": snap.display_mode,
            "displayLabel": DISPLAY_LABEL.get(snap.display_mode, ""),
            "version": snap.version,
        }

    def _chips(self, snap: AppSnapshot) -> list[dict[str, str]]:
        """One chip per sensor with a human-readable reason, so a failure is visible at a glance."""
        out = []
        demo = snap.mode == "demo"
        for key, label in CHIP_LABELS:
            if key == "demo" and not demo:
                continue
            if key in snap.health:
                status, detail = snap.health[key]
                if key in QUIET_UNLESS_FAILING and status in ("ok", "disabled"):
                    continue
                if key in HIDDEN_WHEN_DISABLED and status == "disabled":
                    continue  # by design, not a fault: no tile (the dashboard stays calm)
                detail = detail or self._default_detail(key, status, snap)
            elif key in QUIET_UNLESS_FAILING:
                continue
            else:
                status, detail = "off", "Not used in demo mode" if demo else "Not started"
            out.append({"key": key, "label": label, "status": status, "detail": detail})
        mp = snap.match.map
        if mp is None:
            status, detail = "off", "No map picked yet"
        else:
            status = "ok" if mp.status in ("verified", "synthetic") else "degraded"
            detail = f"{mp.name} · {MAP_STATUS_DETAIL.get(mp.status, mp.status)}"
        out.append({"key": "map", "label": "Map data", "status": status, "detail": detail})
        return out

    @staticmethod
    def _default_detail(key: str, status: str, snap: AppSnapshot) -> str:
        if status == "down":
            return "Stopped"
        if status == "degraded":
            return "Degraded"
        if status == "disabled":
            return "Disabled"
        if key == "gamelink.process":
            if not snap.game_running:
                return "Game not running"
            platform = PLATFORM_LABEL.get(snap.platform or "", "")
            return f"Game running · {platform}" if platform else "Game running"
        if key == "gamelink.window":
            w = snap.window
            if not w:
                return "No game window yet"
            mode = DISPLAY_LABEL.get(snap.display_mode, "")
            return f"{w[2]}×{w[3]} · {mode}" if mode else f"{w[2]}×{w[3]}"
        return OK_DETAIL.get(key, "Running")

    def _pickable(self) -> list[dict[str, str]]:
        """Maps the player can pick by hand: the Test Arena first (the only map with layout data
        today), then every live map sorted by realm and name."""
        reg = self._app.registry
        out = []
        if TEST_MAP_ID in reg:
            t = reg.get(TEST_MAP_ID)
            out.append({"id": t.id, "name": t.name, "realm": t.realm, "status": t.status, "group": TEST_GROUP})
        for m in sorted(reg.available(), key=lambda m: (_realm_key(m.realm), m.name.casefold())):
            if m.id != TEST_MAP_ID:
                out.append({"id": m.id, "name": m.name, "realm": m.realm, "status": m.status, "group": m.realm})
        return out

    def _map(self, snap: AppSnapshot) -> dict[str, Any]:
        # 30 times a second: rebuilt only when the map object changes (the detail layer has hundreds
        # of numbers), and the same dict is handed back so the change test is an identity hit
        mp = snap.match.map
        if mp is not self._map_cache[0]:
            self._map_cache = (mp, map_view(mp))
        return self._map_cache[1]

    def _update_click_through(self) -> None:
        ct = self._click_through and self._pane_window == "overlay" and self._s["mode"] != "idle"
        if ct != self._ct:
            self._ct = ct
            self.uiChanged.emit()

    def _update_pane_visible(self) -> None:
        v = pane_visible(self._pane_mode, self._s["mode"], dismissed=self._dismissed)
        if self._key_show is not None:
            v = self._key_show
        if v != self._pane_visible:
            self._pane_visible = v
            self.paneChanged.emit()

    def _quality(self, snap: AppSnapshot) -> dict[str, Any]:
        """How good the position and data are right now (ui/quality.py), for the pane and the Live page."""
        map_id = str(self._s["map"].get("id") or "")
        md = self._registry_map(map_id)
        n, last = checkpoints_of(snap.match.discovered)
        train = getattr(self, "_training", {}).get(map_id, {})
        return quality_view(
            mode=str(self._s["mode"]),
            player=self._s["player"],
            map_status=str(md.status) if md is not None else str(self._s["map"].get("status") or ""),
            map_known=bool(map_id),
            multi_floor=bool(md is not None and md.is_multi_floor),
            checkpoints=n,
            last_checkpoint_ns=last,
            now_ns=int(self._app.clock.now_ns()),
            training_stage=str(train.get("stage") or ""),
            turn_rough=bool(self._s["calibration"].get("rough", False)),
        )

    # ---- the 3-D map (docs/UI_DESIGN.md "3-D map")
    def set_observed(self, obs: Any) -> None:
        """Walls the depth lane observed (``ui.map3d.live.ObservedMap``, ROUTE frame) - None clears them. Qt thread
        only; the app side (lead) feeds it once the depth lane is wired; QA scenes feed synthetic data."""
        self._observed = obs

    def _refresh_around(self, snap: AppSnapshot, mode: str) -> None:
        """The "around you" view (ui/around.py): which view the pane shows (with hysteresis), the current
        segment's finds and trail (changes only), and where the player is (every tick, change-only). ROUTE frame
        only: nothing here is converted to or from the map frame."""
        m = snap.match
        now = time.monotonic()
        on = self._around_switch.update(
            enabled=self._pane_center == "you",
            # the player's OWN trial, still running: never a spectated camera (review 16), never after the own end
            in_trial=mode == "match" and bool(getattr(m, "own_trial", True)) and not m.outcome,
            locked=ar.pose_locked(m.pose),
            now=now,
        )
        self._set("aroundOn", on, self.aroundOnChanged)
        self._refresh_review(snap, mode)
        if not on:
            self._around_radius = None
            self._around_drawn = None  # the tally counts as the map view does at once
            if self._around_off_at is None:
                self._around_off_at = now
            # what the view showed stays until its fade-out (250 ms in QML) has ended: no jump while it fades
            if self._s["aroundAt"] and now - self._around_off_at >= AROUND_FADE_S:
                self._set("around", dict(EMPTY_AROUND), self.aroundChanged)
                self._set("aroundAt", {}, self.aroundAtChanged)
                self._set("aroundHead", [], self.aroundHeadChanged)
                self._set("aroundArrows", [], self.aroundArrowsChanged)
                self._around_chunks = (None, ([], -1.0))
                self._set("aroundLinked", [], self.aroundLinkedChanged)
                self._around_linked_key = None
            return
        self._around_off_at = None
        if m.linked_trails is not self._around_linked_key:  # a relink (or a new segment): rarely
            self._around_linked_key = m.linked_trails
            self._set("aroundLinked", ar.linked_view(m.linked_trails), self.aroundLinkedChanged)
        walked = _f(m.walked_m, 0.0)
        seg = _i(m.segment)
        finds, before, faded = ar.current_finds(m.discovered, seg, walked)
        if self._tick % 3 == 0 or not self._s["aroundAt"]:
            trail = m.seg_trail
            key = (seg, len(trail), trail[-1][2] if trail else -1.0, math.floor(walked))
            if self._around_chunks[0] != key:  # the pieces change only when the trail grows: not per tick
                closed, cur = ar.trail_chunks(trail, walked)
                split = trail[-len(cur)][2] if cur and len(cur) < len(trail) else -1.0
                self._around_chunks = (key, (closed, split))
            closed, split = self._around_chunks[1]
            self._around_split = (seg, split)
            models = self._around_model_faces() if self._map_view == "3d" else None
            self._set(
                "around",
                {
                    "seg": seg,
                    "cause": m.segment_cause,
                    "before": ar.before_view(before, m.segment_cause),
                    "faded": faded,
                    "finds": [
                        {**it, "r": BASEMENT_AREA_M} if it["kind"] == "basement" else it
                        for it in ar.finds_view(finds, walked, models)
                    ],
                    "trail": closed,
                    "errBase": ar.ERR_BASE_M,
                    "errPer": ar.ERR_PER_M,
                    "fadeSharp": ar.FADE_SHARP_M,
                    "fadeFloorM": ar.FADE_FLOOR_M,
                    "fadeFloor": ar.FADE_FLOOR,
                    "errDrop": ar.ERR_DROP_M,
                    "squash": _squash3d() if models is not None else 1.0,
                    "symbolM": _symbol_m(),
                    "view3d": models is not None,
                },
                self.aroundChanged,
            )
        rp = ar.route_pose(m.pose)
        # no pose yet: the route's origin, looking "up" - the route frame's up IS the way the player looks at the start
        x, y, heading = rp if rp is not None else (0.0, 0.0, 0.0)
        # (the heading in the ROUTE frame is the counted turn since the start: no world-heading sigma applies)
        radius = self._around_radius or ar.RADIUS_MIN_M
        arrows, nearest = ar.arrows_view(finds, (x, y), walked, radius)
        shown = {id(d) for d in ar.on_screen(finds, (x, y), radius, arrows)}
        self._around_drawn = {n for n, d in enumerate(m.discovered) if id(d) in shown}
        self._around_radius = ar.next_radius(self._around_radius, nearest)
        # the open piece of trail and the pointers are their OWN properties, emitted only when they change: a Shape
        # whose path is handed a new list re-tessellates and costs a second frame, so nothing drawn as a path rides on
        # the per-tick position (the last leg from the open piece to the dot is a plain line in QML)
        head = ar.trail_head(m.seg_trail, self._around_split[1] if self._around_split[0] == seg else -1.0)
        self._set("aroundHead", head, self.aroundHeadChanged)
        self._set("aroundArrows", arrows, self.aroundArrowsChanged)
        self._set(
            "aroundAt",
            {
                "x": round(x, 2),
                "y": round(y, 2),
                "heading": round(heading, 1),
                "walked": round(walked, 1),
                "radius": self._around_radius,
                "placed": rp is not None,
            },
            self.aroundAtChanged,
        )

    def _refresh_review(self, snap: AppSnapshot, mode: str) -> None:
        """The whole trial's own route once it is over (escaped / died / the trial ended): ui/around.review_view.
        Built only when what it reads changed; empty in a trial and without a route."""
        m = snap.match
        if mode != "review" and not m.outcome:
            if self._s["aroundReview"]:
                self._set("aroundReview", {}, self.aroundReviewChanged)
            self._around_review_key = None
            return
        key = (m.past_trails, m.seg_trail, m.discovered, m.linked_trails, self._map_view)
        if self._around_review_key is not None and all(
            a is b for a, b in zip(key, self._around_review_key, strict=True)
        ):
            return
        self._around_review_key = key
        models = self._around_model_faces() if self._map_view == "3d" else None
        view = ar.review_view(m, models)
        if view:
            view = {**view, "squash": _squash3d() if models is not None else 1.0, "symbolM": _symbol_m(),
                    "view3d": models is not None}  # fmt: skip
        self._set("aroundReview", view, self.aroundReviewChanged)

    def _around_model_faces(self) -> dict[str, list]:
        """3-D models per (kind, state) for the "around you" view - built once (theme tokens are constant)."""
        if not self._around_models:
            from .map3d import live

            th = self._theme3d()
            for kind in ("generator", "exit_gate", "pallet", "vault"):
                for state in ("", "completed") if kind == "generator" else ("",):
                    self._around_models[ar.model_key(kind, state)] = live.find_model(kind, state, th)
        return self._around_models

    def _map3d(self, snap: AppSnapshot, mode: str) -> dict[str, Any]:
        from .map3d import live

        mp = snap.match.map
        if mp is None or not mp.floors:
            self._map3d_keys = {}
            return dict(EMPTY_MAP3D)
        th = self._theme3d()
        pose = snap.match.pose
        dot = map3d_dot(pose)
        keys = self._map3d_keys
        out = dict(self._s["map3d"]) if self._s["map3d"].get("id") == mp.id else dict(EMPTY_MAP3D)
        t0 = time.perf_counter()
        changed = []
        # the map: its roof comes off the building the dot is in (only with a dot; an area is not a place)
        pos = (float(pose.x), float(pose.y)) if dot and pose is not None and not mp.is_multi_floor else None
        home = next((st.id for st in mp.structures if pos is not None and _inside(pos, st.polygon_m)), "")
        kb = (id(mp), self._map_tiles, home)
        if keys.get("base") != kb:
            keys["base"] = kb
            out["zReserve"] = live.z_reserve(mp)
            out["base"] = live.base_layer(mp, th, level=None, reference=self._map_tiles, pos_m=pos if home else None)
            changed.append("base")
        # spots and the finds with a pin: the same lists the 2-D layers draw from
        spots = map3d_spots(self._s["gens"], self._s["gates"])
        disc = self._s["discovered"] or {}
        finds = (
            map3d_finds(disc.get("items") or [])
            if disc.get("frame") == "map" and not (pose is not None and pose.relative) and mode != "loading"
            else []
        )
        ko = (id(mp), tuple(spots), tuple(finds))
        if keys.get("objects") != ko:
            keys["objects"] = ko
            out["objects"] = live.object_layer(mp, th, spots, finds)
            # the generators standing as models: their 2-D badge stands on the model's top
            out["models"] = [sp.id for sp in spots if sp.kind == "generator"]
            changed.append("objects")
        # observed walls: on the map only with a dot, else in the inset in the route frame
        obs = getattr(self, "_observed", None)
        at, xf_key = "", None
        if obs is not None and (obs.walls or obs.cells):
            if dot and pose is not None and route_to_map(0.0, 0.0, pose) is not None:
                o, ux = route_to_map(0.0, 0.0, pose), route_to_map(1.0, 0.0, pose)
                at = "map"
                xf_key = (round(o[0] * 4), round(o[1] * 4), round(math.degrees(math.atan2(ux[1] - o[1], ux[0] - o[0]))))  # type: ignore[index]
            else:
                at = "inset"
        kw = (getattr(obs, "seq", None), at, xf_key)
        if keys.get("walls") != kw:
            keys["walls"] = kw
            if at == "map":
                out["walls"], out["inset"] = live.wall_layer(obs, th, lambda x, y: route_to_map(x, y, pose)), []
            elif at == "inset":
                out["walls"], out["inset"] = [], live.wall_layer(obs, th, None)
            else:
                out["walls"], out["inset"] = [], []
            changed.append("walls")
        if not changed and out.get("id") == mp.id:
            return self._s["map3d"]
        ms = (time.perf_counter() - t0) * 1000.0
        out.update(
            {
                "on": True,
                "id": mp.id,
                **live.view_params(),
                "w": float(mp.width_m or 96.0),
                "h": float(mp.height_m or 96.0),
                "floors": live.floors_of(mp),
                "wallsAt": at,
                "ms": round(ms, 2),
            }
        )
        log.debug("map3d rebuilt %s in %.1f ms", "+".join(changed), ms)
        return out

    def _map3d_at(self, pose: Any) -> dict[str, Any]:
        """Where the player is in the ROUTE frame, and facing where (for the inset). Empty without walls."""
        obs = getattr(self, "_observed", None)
        if obs is None or pose is None or self._s["map3d"].get("wallsAt") != "inset":
            return {}
        if pose.relative:
            rx, ry = _f(pose.x), _f(pose.y)
            hd = _f(pose.heading_deg)
        elif pose.rel_xy is not None:
            rx, ry = _f(pose.rel_xy[0]), _f(pose.rel_xy[1])
            hd = (_f(pose.heading_deg) - _f(pose.psi_deg)) % 360.0
        else:
            return {}
        return {"x": round(rx, 2), "y": round(ry, 2), "heading": round(hd, 1)}

    def _theme3d(self) -> dict[str, object]:
        th = getattr(self, "_theme_cache", None)
        if th is None:
            from .theme import theme

            th = self._theme_cache = theme(self._app.settings.ui.palette)
        return th

    @Slot(str, int, float, result="QVariantMap")
    def map3dFor(self, map_id: str, level: int, yaw: float = 0.0) -> dict[str, Any]:
        """The 3-D map of any map for the Maps page: the map with its reference layout and the spots learned from
        the player's trials. ``level``: the floor shown on a two-floor map (-1 = not chosen: every floor a ghost).
        ``yaw``: the page's turn (degrees; dragging turns the model, a double-click resets it to 0)."""
        from .map3d import live

        reg = getattr(self._app, "maps", None) or self._app.registry
        try:
            mp = reg.get(map_id) if map_id and map_id in reg else None
        except Exception:
            mp = None
        if mp is None or not mp.floors:
            return dict(EMPTY_MAP3D)
        th = self._theme3d()
        t0 = time.perf_counter()
        lvl = int(level) if int(level) >= 0 and mp.is_multi_floor else None
        spots = [
            live.Spot(
                g.id,
                "generator",
                _f(g.pos_m[0]),
                _f(g.pos_m[1]),
                "learned",
                live.spot_conf(_f(g.sigma_m, 4.0)),
                floor=g.floor,
            )
            for g in mp.generators
            if str(g.id).startswith("learned_")
        ] + [
            live.Spot(
                e.id,
                "exit_gate",
                _f(e.pos_m[0]),
                _f(e.pos_m[1]),
                "learned",
                live.spot_conf(_f(e.sigma_m, 4.0)),
                facing=_f(getattr(e, "facing_deg", None), -1.0),
                floor=getattr(e, "floor", "ground"),
            )
            for e in mp.exit_gates
            if str(e.id).startswith("learned_")
        ]
        turn = live.Turn.of(mp, float(yaw))
        base = live.base_layer(mp, th, level=lvl, reference=True, turn=turn)
        objects = live.object_layer(mp, th, spots, [], turn=turn)
        return {
            "on": True,
            "id": mp.id,
            "base": base,
            "objects": objects,
            "models": [sp.id for sp in spots if sp.kind == "generator"],
            "walls": [],
            "inset": [],
            "wallsAt": "",
            "zReserve": live.z_reserve(mp),
            **live.view_params(),
            "yaw": round(float(yaw) % 360.0, 2),
            "w": turn.w if turn is not None else float(mp.width_m or 96.0),
            "h": turn.h if turn is not None else float(mp.height_m or 96.0),
            "floors": live.floors_of(mp),
            "level": -1 if lvl is None else lvl,
            "learned": len(spots),
            "ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }

    def _registry_map(self, map_id: str) -> MapData | None:
        reg = self._app.registry
        try:
            return reg.get(map_id) if map_id and map_id in reg else None
        except Exception:
            return None

    def _player(self, snap: AppSnapshot) -> dict[str, Any]:
        p = snap.match.pose
        if p is None:
            return {
                "status": "no_map",
                "x": 0.0,
                "y": 0.0,
                "heading": -1.0,
                "sigma": -1.0,
                "conf": 0.0,
                "relative": True,
                "display": "none",
                "switchSeq": 0,
                "reason": "",
            }
        x, y = _f(p.x, float("nan")), _f(p.y, float("nan"))
        display = str(getattr(p, "display", "") or "")
        relative = bool(p.relative) or not (math.isfinite(x) and math.isfinite(y))  # no usable fix: breadcrumb
        # Round 4: "area" / "none" = the pane may not draw a dot. MapCanvas reads ``display`` itself: soft
        # regions (``bridge.regions``) for "area", nothing of the player for "none", plus ``reason``.
        heading = _f(p.heading_deg, -1.0)
        if display in ("area", "none") and self._s["map"].get("w"):
            # nothing of the player's position is drawn on a map under "area" / "none" (soft regions come from
            # bridge.regions, "around you" from bridge.aroundAt): the dict changes only with what IS shown, and
            # the pane repaints only when its content changes (perf review: a `player` emit on every pose)
            return {
                "display": display,
                "switchSeq": _i(getattr(p, "switch_seq", 0)),
                "reason": str(getattr(p, "reason", "") or ""),
                "status": p.status.value,
                "x": 0.0,
                "y": 0.0,
                "heading": -1.0,
                "sigma": -1.0,
                "conf": 0.0,
                "relative": relative,
            }
        return {
            "display": display,
            "switchSeq": _i(getattr(p, "switch_seq", 0)),
            "reason": str(getattr(p, "reason", "") or ""),
            "status": p.status.value,
            "x": round(x, 2) if math.isfinite(x) else 0.0,
            "y": round(y, 2) if math.isfinite(y) else 0.0,
            "heading": round(heading % 360.0, 1) if heading >= 0 and _f(p.heading_sigma_deg, 180.0) < 60 else -1.0,
            "sigma": _f(p.sigma_m, -1.0, 2),
            "conf": _f(p.confidence, 0.0, 2),
            "relative": relative,
        }

    def _library(self, snap: AppSnapshot) -> dict[str, Any]:
        reg = self._app.registry
        maps = sorted(reg.available(), key=lambda m: (m.realm, m.name))
        rough = bool(calibration_view_dict(snap.calibration).get("rough", True))
        key = (tuple((p, p.basis) for p in snap.learn.maps), rough, len(maps))
        if getattr(self, "_training_key", None) != key:  # only when what it is built from changed
            self._training_key = key
            self._training = map_training(maps, snap.learn.maps, rough)
        train: dict[str, Any] = self._training
        trials = {p.map_id: p.trials for p in snap.learn.maps}
        played = sorted(
            (m for m in maps if trials.get(m.id, 0) > 0),
            key=lambda m: (-train[m.id]["score"], m.name),
        )
        return {
            "counts": snap.map_counts,
            "maps": [
                {"id": m.id, "name": m.name, "realm": m.realm, "status": m.status, "train": train[m.id]} for m in maps
            ],
            "learned": {p.map_id: p.line() for p in snap.learn.maps},
            # the Learning page's list: every map played in learn mode, best trained first
            "training": [{"id": m.id, "name": m.name, "trials": trials[m.id], **train[m.id]} for m in played],
        }

    # ------------------------------------------------------------------ properties
    mode = Property(str, lambda self: self._s["mode"], notify=modeChanged)
    link = Property("QVariantMap", lambda self: self._s["link"], notify=linkChanged)
    chips = Property("QVariantList", lambda self: self._s["chips"], notify=chipsChanged)
    map = Property("QVariantMap", lambda self: self._s["map"], notify=mapChanged)
    gens = Property("QVariantList", lambda self: self._s["gens"], notify=gensChanged)
    gates = Property("QVariantList", lambda self: self._s["gates"], notify=gatesChanged)
    player = Property("QVariantMap", lambda self: self._s["player"], notify=playerChanged)
    trail = Property("QVariantList", lambda self: self._s["trail"], notify=trailChanged)
    crumbs = Property("QVariantList", lambda self: self._s["crumbs"], notify=crumbsChanged)
    hypotheses = Property("QVariantList", lambda self: self._s["hyp"], notify=hypothesesChanged)
    regions = Property("QVariantList", lambda self: self._s["regions"], notify=regionsChanged)
    terror = Property("QVariantMap", lambda self: self._s["terror"], notify=terrorChanged)
    hud = Property("QVariantMap", lambda self: self._s["hud"], notify=hudChanged)
    library = Property("QVariantMap", lambda self: self._s["library"], notify=libraryChanged)
    underlay = Property("QVariantMap", lambda self: self._s["underlay"], notify=underlayChanged)
    activity = Property("QVariantMap", lambda self: self._s["activity"], notify=activityChanged)
    learn = Property("QVariantMap", lambda self: self._s["learn"], notify=learnChanged)
    paneOpacity = Property(float, lambda self: self._pane_opacity, notify=paneOpacityChanged)
    paneOpacityMin = Property(float, lambda self: PANE_OPACITY_MIN, constant=True)
    paneOpacityMax = Property(float, lambda self: PANE_OPACITY_MAX, constant=True)
    paneSize = Property(int, lambda self: self._pane_size, notify=paneSizeChanged)
    paneSizeSteps = Property("QVariantList", lambda self: list(PANE_SIZE_STEPS), constant=True)
    pickableMaps = Property("QVariantList", lambda self: self._pickable_maps, constant=True)
    # Window mode is a normal window: interactions are simply on (click-through is an overlay thing).
    # Click-through is an overlay-in-a-trial thing: a window simply takes clicks, and outside trials
    # the overlay takes them too (drag it by its header to position it).
    clickThrough = Property(bool, lambda self: self._ct, notify=uiChanged)
    paneMode = Property(str, lambda self: self._pane_mode, notify=paneChanged)
    paneWindow = Property(str, lambda self: self._pane_window, notify=paneChanged)
    paneVisible = Property(bool, lambda self: self._pane_visible, notify=paneChanged)
    mapCallouts = Property(str, lambda self: self._map_callouts, notify=mapDetailChanged)  # clock | zones | off
    mapTiles = Property(bool, lambda self: self._map_tiles, notify=mapDetailChanged)
    lockZoom = Property(bool, lambda self: self._lock_zoom, notify=mapDetailChanged)
    mapView = Property(str, lambda self: self._map_view, notify=mapDetailChanged)  # 2d | 3d
    paneCenter = Property(str, lambda self: self._pane_center, notify=mapDetailChanged)  # you | map
    around = Property("QVariantMap", lambda self: self._s["around"], notify=aroundChanged)
    aroundAt = Property("QVariantMap", lambda self: self._s["aroundAt"], notify=aroundAtChanged)
    aroundOn = Property(bool, lambda self: self._s["aroundOn"], notify=aroundOnChanged)
    # earlier segments' trails a relink brought back (route frame of the current segment), and the whole trial's own
    # route after it ended (ui/around.py linked_view / review_view)
    # 1.0 = between beats .. 0.45 = the low of a beat (10 Hz steps while a heartbeat is heard, else 1.0)
    heartBeat = Property(float, lambda self: self._s["heartBeat"], notify=heartBeatChanged)
    # the open piece of the segment's trail (to the dot, which QML joins with a line) and the edge pointers
    aroundHead = Property("QVariantList", lambda self: self._s["aroundHead"], notify=aroundHeadChanged)
    aroundArrows = Property("QVariantList", lambda self: self._s["aroundArrows"], notify=aroundArrowsChanged)
    aroundLinked = Property("QVariantList", lambda self: self._s["aroundLinked"], notify=aroundLinkedChanged)
    aroundReview = Property("QVariantMap", lambda self: self._s["aroundReview"], notify=aroundReviewChanged)
    # the 3-D map's layers for the pane (ui/map3d/live.py), rebuilt on change only; and where the player is in
    # the ROUTE frame (the "around you" inset moves its content, it never rebuilds it per frame)
    map3d = Property("QVariantMap", lambda self: self._s["map3d"], notify=map3dChanged)
    map3dAt = Property("QVariantMap", lambda self: self._s["map3dAt"], notify=map3dAtChanged)
    quitting = Property(bool, lambda self: getattr(self, "_quitting", False), notify=quittingChanged)
    calibration = Property("QVariantMap", lambda self: self._s["calibration"], notify=calibrationChanged)
    discovered = Property("QVariantMap", lambda self: self._s["discovered"], notify=discoveredChanged)
    # how good the position and data are, always (ui/quality.py): level 0-3, words, basis, what helps now
    quality = Property("QVariantMap", lambda self: self._s["quality"], notify=qualityChanged)
    # finds of this trial the pane does NOT draw (no position earned yet): {"generator": n, "exit_gate": m}
    noted = Property("QVariantMap", lambda self: self._s["noted"], notify=notedChanged)
    routes = Property("QVariantMap", lambda self: self._s["routes"], notify=routesChanged)
    playback = Property("QVariantMap", lambda self: self._s["playback"], notify=playbackChanged)
    playPos = Property(float, lambda self: self._play_pos, notify=playPosChanged)
    playing = Property(bool, lambda self: self._playing, notify=playStateChanged)
    playSpeed = Property(float, lambda self: self._play_speed, notify=playStateChanged)
    # False while a trial is loading or running: watching back waits (Routes is only ever outside a trial)
    playAllowed = Property(bool, lambda self: self._play_allowed, notify=playStateChanged)
    playFrame = Property(int, lambda self: self._play_frame, notify=playFrameChanged)  # 0 = no frame
    playCursor = Property("QVariantMap", lambda self: self._s["playCursor"], notify=playCursorChanged)
    frameProvider = Property(bool, lambda self: self._frame_provider, notify=playFrameChanged)
    keepMediaGb = Property(float, lambda self: self._keep_media, notify=keepMediaChanged)
    footageOptions = Property("QVariantList", lambda self: list(FOOTAGE_GB), constant=True)
    dpcMin = Property(float, lambda self: DPC_MIN, constant=True)
    dpcMax = Property(float, lambda self: DPC_MAX, constant=True)
    isDemo = Property(bool, lambda self: self._app.mode == "demo", constant=True)
    # The dashboard stays up during a trial (settings.ui.dashboard_in_trial, the default since
    # 2026-12-14: the map picker and the trial controls are there). With the setting off a detected trial
    # hides it so only the pane remains - except demo trials and trials started by hand (the Stop button).
    showDashboardInMatch = Property(
        bool,
        lambda self: (
            bool(self._app.settings.ui.dashboard_in_trial)
            or self._app.mode == "demo"
            or bool(self._s["hud"].get("trialManual"))
        ),
        notify=hudChanged,
    )
    dashboardInTrial = Property(bool, lambda self: bool(self._app.settings.ui.dashboard_in_trial), notify=hudChanged)
    # ... and when the player starts the app a second time: that launch only asks this copy for its
    # dashboard (core/single_instance.py). Until the trial is over; afterwards it shows anyway.
    dashboardForced = Property(bool, lambda self: self._dash_forced, notify=dashboardChanged)
    genHotkey = Property(str, lambda self: self._hotkey_name("generator"), constant=True)
    gateHotkey = Property(str, lambda self: self._hotkey_name("exit_gate"), constant=True)
    noteHotkey = Property(str, lambda self: self._hotkey_name("note"), constant=True)
    floorHotkey = Property(str, lambda self: self._hotkey_name("floor_change"), constant=True)
    # how long a key's confirmation stays (the pane's toast fades out over its last 400 ms)
    markFlashMs = Property(int, lambda self: int(MARK_FLASH_S * 1000), constant=True)
    paneHotkey = Property(str, lambda self: self._hotkey_name("minimap"), constant=True)  # show / hide the minimap
    # the pane's key strip: [{key, kind}] in key order, from the live keymap (read once, like the names above)
    paneKeys = Property("QVariantList", lambda self: pane_keys(self._app.keymap.hotkeys), constant=True)

    def _hotkey_name(self, kind: str) -> str:
        from ..input.keymap import VK_NAME

        for vk, k in self._app.keymap.hotkeys.items():
            if k == kind:
                return VK_NAME.get(vk, f"0x{vk:02X}")
        return ""

    # ------------------------------------------------------------------ intents (QML -> app)
    def _now(self) -> int:
        return self._app.clock.now_ns()

    @Slot(float, float)
    def tapMap(self, x_m: float, y_m: float) -> None:
        self._app.bus.publish(UserFix(ts_ns=self._now(), pos_m=(float(x_m), float(y_m)), radius_m=3.0))

    @Slot(float)
    def setHeading(self, heading_deg: float) -> None:
        self._app.bus.publish(UserHeadingFix(ts_ns=self._now(), heading_deg=float(heading_deg) % 360.0))

    @Slot(str)
    def confirmMap(self, map_id: str) -> None:
        self._app.bus.publish(UserMapOverride(ts_ns=self._now(), map_id=map_id))

    @Slot()
    def startTrial(self) -> None:
        """Dashboard "Start trial": the pane appears now, before automatic detection exists (M3)."""
        self._app.bus.publish(UserTrialControl(ts_ns=self._now(), action="start", role=Role.SURVIVOR))

    @Slot()
    def stopTrial(self) -> None:
        self._app.bus.publish(UserTrialControl(ts_ns=self._now(), action="stop"))

    @Slot(str, str)
    def markGen(self, gen_id: str, state: str) -> None:
        self._app.bus.publish(UserMarkGenerator(ts_ns=self._now(), gen_id=gen_id, state=state))

    @Slot(bool)
    def setClickThrough(self, on: bool) -> None:
        self._click_through = bool(on)
        self._update_click_through()

    @Slot(float)
    def setPaneOpacity(self, value: float) -> None:
        """Dashboard slider: applies to the pane at once, persists to settings.json shortly after."""
        v = clamp_opacity(value)
        if v == self._pane_opacity:
            return
        self._pane_opacity = v
        self._app.settings.ui.pane_opacity = v
        self.paneOpacityChanged.emit()
        self._save_timer.start()  # restarts while the slider moves: one write per drag

    @Slot(int)
    def setPaneSize(self, value: int) -> None:
        """Dashboard size switch: snaps to a step, the overlay takes it at once (ui/pane_window.py
        keeps its anchored corner on the screen), saved to settings.json shortly after by the app."""
        v = snap_pane_size(value)
        if v == self._pane_size:
            return
        self._pane_size = v
        self._app.settings.ui.pane_size = v
        self.paneSizeChanged.emit()
        self._save_timer.start()

    # ---- the pane: when it is shown and as what
    @Slot(str)
    def setPaneMode(self, value: str) -> None:
        """Auto | On | Off (dashboard pane card and rail). Applies at once, saved shortly after."""
        v = norm_pane_mode(value)
        self._dismissed = False  # an explicit choice always wins over a closed window
        self._key_show = None  # ... and over the key
        if v != self._pane_mode:
            log.info("minimap: %s -> %s (ui mode %s)", self._pane_mode, v, self._s["mode"])
            self._pane_mode = v
            self._app.settings.ui.pane_mode = v
            self.request_save()
            self.paneChanged.emit()
        self._update_pane_visible()

    @Slot()
    def cyclePaneMode(self) -> None:
        """Rail button: Auto -> On -> Off -> Auto."""
        self.setPaneMode(PANE_MODES[(PANE_MODES.index(self._pane_mode) + 1) % len(PANE_MODES)])

    @Slot()
    def togglePane(self) -> None:
        """The in-game minimap key (F7 by default): show or hide the pane NOW. It never changes the
        saved Auto / On / Off choice (that is the dashboard's switch): the wish lasts until the next
        press, the start of the next trial or the return to the menus. As a shortcut to the switch it
        left the minimap Off for good after one press, with the dashboard hidden during trials."""
        want = not self._pane_visible
        by_mode = pane_visible(self._pane_mode, self._s["mode"])
        self._dismissed = False
        self._key_show = None if want == by_mode else want
        log.info(
            "minimap key: %s for now (saved choice %s, ui mode %s)",
            "shown" if want else "hidden",
            self._pane_mode,
            self._s["mode"],
        )
        self._update_pane_visible()

    @Slot(str)
    def setPaneWindow(self, value: str) -> None:
        """Overlay | Window. The window controller re-creates the window styles live (no restart)."""
        v = norm_pane_window(value)
        if v == self._pane_window:
            return
        self._pane_window = v
        self._app.settings.ui.pane_window = v
        self.request_save()
        self._update_click_through()  # first: a window is never click-through, the switch reads it
        self.paneChanged.emit()

    # ---- map detail: callout labels and the tile layer (pane + dashboard maps), applied live, saved
    @Slot(str)
    def setMapCallouts(self, value: str) -> None:
        v = norm_map_callouts(value)
        if v == self._map_callouts:
            return
        self._map_callouts = v
        self._app.settings.ui.map_callouts = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(bool)
    def setMapTiles(self, on: bool) -> None:
        v = bool(on)
        if v == self._map_tiles:
            return
        self._map_tiles = v
        self._app.settings.ui.map_tiles = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(bool)
    def setLockZoom(self, on: bool) -> None:
        """The pane zooms in a little while a LOCKED dot is shown (True) or never (False)."""
        v = bool(on)
        if v == self._lock_zoom:
            return
        self._lock_zoom = v
        self._app.settings.ui.lock_zoom = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(str)
    def setMapView(self, view: str) -> None:
        """The map drawn top-down ("2d") or oblique ("3d") on the Maps page and the pane."""
        v = norm_map_view(view)
        if v == self._map_view:
            return
        self._map_view = v
        self._app.settings.ui.map_view = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(str)
    def setPaneCenter(self, center: str) -> None:
        """In a trial without a LOCKED dot the pane centres on the player ("you") or shows the map ("map")."""
        v = ar.norm_center(center)
        if v == self._pane_center:
            return
        self._pane_center = v
        self._app.settings.ui.pane_center = v
        self.request_save()
        self.mapDetailChanged.emit()

    @Slot(bool)
    def setDashboardInTrial(self, on: bool) -> None:
        """Keep the dashboard open during detected trials (True) or leave only the minimap (False)."""
        if bool(on) == bool(self._app.settings.ui.dashboard_in_trial):
            return
        self._app.settings.ui.dashboard_in_trial = bool(on)
        self.request_save()
        self.hudChanged.emit()

    @Slot()
    def showDashboard(self) -> None:
        """Show the dashboard even though a detected trial hides it (a second launch asked for it).
        Only DURING a trial is there anything to override: asked for in the menus, the flag would
        stay set and keep the dashboard up through the whole next trial (review 5)."""
        if self._s["mode"] in ("loading", "match") and not self._dash_forced:
            self._dash_forced = True
            self.dashboardChanged.emit()

    @Slot()
    def requestQuit(self) -> None:
        """THE way to end the app from the UI: the dashboard's X, an exit request file, a finished
        screenshot run. Marks the app as quitting first, so the pane window (which otherwise answers a
        close by hiding) lets go - a vetoed close would cancel the quit and leave the process running
        with no window to close it from."""
        from PySide6.QtCore import QCoreApplication

        self._quitting = True
        self.quittingChanged.emit()
        QCoreApplication.quit()

    @Slot()
    def dismissPane(self) -> None:
        """The player closed the pane WINDOW: hide it until the next trial (or the next explicit
        choice). Closing an always-on window means "not always": back to Auto, hidden for now."""
        if self._pane_mode == "on":
            self._pane_mode = "auto"
            self._app.settings.ui.pane_mode = "auto"
            self.request_save()
            self.paneChanged.emit()
        self._dismissed = True
        self._update_pane_visible()

    def request_save(self) -> None:
        """Write settings.json once, shortly after the last change (slider drags, window moves)."""
        self._save_timer.start()

    # ---- mouse turn rate (Calibrate page)
    @Slot(str, str, result=bool)
    def setTurnRate(self, text: str, unit: str) -> bool:
        """The player's own turn rate ("turn" = counts per full turn, "deg" = degrees per count).
        False = not a plausible number (nothing changes). Saving + re-applying runs off the Qt thread."""
        dpc = parse_turn_rate(text, unit)
        if dpc is None:
            return False
        self._run(self._app.set_turn_rate_override, dpc, name="ui.turn_rate")
        return True

    @Slot(str, str, result=float)
    def parseTurnRate(self, text: str, unit: str) -> float:
        """Live preview for the field: degrees per count, or -1 when it is not a plausible number."""
        dpc = parse_turn_rate(text, unit)
        return -1.0 if dpc is None else dpc

    @Slot()
    def clearTurnRate(self) -> None:
        """Back to the learned (or placeholder) value."""
        self._run(self._app.set_turn_rate_override, None, name="ui.turn_rate")

    # ---- routes (Routes page): file I/O and re-learning, never on the Qt thread
    @Slot()
    def refreshRoutes(self) -> None:
        self._routes_job(None)

    @Slot(str, int, float, float, float)
    @Slot(str, int, float, float, float, float)
    @Slot(str, int, float, float, float, float, "QVariantList")
    def placeRoute(
        self, session: str, trial: int, x0: float, y0: float, psi_deg: float, scale: float = 1.0, pins: Any = ()
    ) -> None:
        vals = (_f(x0, float("nan")), _f(y0, float("nan")), _f(psi_deg, float("nan")))
        size = _f(scale, float("nan"))
        if not session or not all(math.isfinite(v) for v in (*vals, size)) or size <= 0.0:
            return
        # the turn rate the page drew the route with: the placement is only true for that shape
        key = f"{session}#{int(trial)}"
        item = next((r for r in self._s["routes"].get("items", []) if r.get("key") == key), None)
        dpc = (item or {}).get("dpc") or None
        if self._pb_data is not None and self._pb_key == key and self._pb_data.dpc > 0.0:
            dpc = self._pb_data.dpc  # the timed line is the one drawn; the list may be newer (a digest)

        knowledge = self._app.knowledge  # the closure runs on a worker thread: no reference to self
        digest = getattr(self._app, "digest", None)
        moved = pins_from(_plain(pins))
        more: dict[str, Any] = {"pins": moved} if moved else {}

        def place() -> None:
            from ..learning import placement

            placement.place_trial(knowledge, session, int(trial), *vals, scale=size, dpc=dpc, **more)
            if moved and digest is not None:
                digest.request()  # look at the stretches between them now, not at the next poll

        self._routes_job(place)

    @Slot(str, int)
    def unplaceRoute(self, session: str, trial: int) -> None:
        if not session:
            return

        knowledge = self._app.knowledge

        def unplace() -> None:
            from ..learning import placement

            placement.unplace_trial(knowledge, session, int(trial))

        self._routes_job(unplace)

    @Slot(str, result="QVariantMap")
    def routeMap(self, map_id: str) -> dict[str, Any]:
        """Outline, structures and the reference underlay of any map (the selected route's)."""
        mp = self._registry_map(map_id)
        # the map's own candidate spots: the stops of a well-placed route sit on them
        gens = [
            {"x": _f(g.pos_m[0]), "y": _f(g.pos_m[1])}
            for g in (getattr(mp, "generators", None) or [])
            if getattr(g, "floor", "ground") == "ground"
        ]
        gates = [
            {"x": _f(g.pos_m[0]), "y": _f(g.pos_m[1]), "facing": _f(getattr(g, "facing_deg", None), -1.0)}
            for g in (getattr(mp, "exit_gates", None) or [])
        ]
        return {"map": map_view(mp), "underlay": overlay_view(mp, overlays_dir()), "gens": gens, "gates": gates}

    # ---- watching a trial back (Routes page). Loading and decoding run off the Qt thread in plain
    # objects; this side only polls them (refresh) and forwards the player's wishes.
    def install_frame_provider(self, engine: Any) -> None:
        """Serve playback frames to QML as ``image://routeframe/<n>`` (call once, before Main.qml loads)."""
        engine.addImageProvider("routeframe", make_frame_provider(self.frame_store))
        self._frame_provider = True
        self.playFrameChanged.emit()

    @Slot(str, int)
    def openPlayback(self, session: str, trial: int) -> None:
        """Load a trial for watching back (the Routes page's selection). Cheap when it is the loaded one."""
        if not session:
            return
        key = f"{session}#{int(trial)}"
        if not self._play_allowed:
            # a trial is loading or running (the dashboard stays open by default now): reading a
            # session's events and routes in this interpreter waits until it is over (review 10)
            self._pb_wanted = (session, int(trial))
            return
        self._pb_wanted = None
        if key == self._pb_key and self._s["playback"].get("state") != "unavailable":
            return  # loaded or loading (an unavailable one is tried again: it may be learned by now)
        from ..config.paths import recordings_dir

        self._trial_player.close()
        self._pb_key, self._pb_data, self._pb_path_t = key, None, None
        self._check_geo.pop(key, None)
        self._play_pos, self._playing, self._play_speed = 0.0, False, 1.0
        self.playPosChanged.emit()
        self.playStateChanged.emit()
        self._set("playCursor", {}, self.playCursorChanged)
        self._set("playback", {"state": "loading", "key": key}, self.playbackChanged)
        self._run(self._pb_loader.run, key, session, int(trial), recordings_dir(), name="ui.playback.load")

    @Slot(bool)
    def setPlaybackActive(self, on: bool) -> None:
        """The Routes page is on screen (True) or not: nothing decodes while nobody can see it."""
        self._pb_active = bool(on)
        self._sync_player()

    @Slot()
    def closePlayback(self) -> None:
        self._pb_active = False
        self._sync_player()

    @Slot(bool)
    def setPlaying(self, on: bool) -> None:
        if self._trial_player.is_open:
            self._trial_player.set_playing(bool(on))
            self._poll_player()

    @Slot()
    def togglePlaying(self) -> None:
        self.setPlaying(not self._playing)

    @Slot(float)
    def setPlaySpeed(self, speed: float) -> None:
        if self._trial_player.is_open:
            self._trial_player.set_speed(_f(speed, 1.0))
            self._poll_player()

    @Slot(float)
    def seekPlayback(self, t: float) -> None:
        v = _f(t, float("nan"))
        if self._trial_player.is_open and math.isfinite(v):
            self._trial_player.seek(v)
            self._poll_player()

    @Slot(int)
    def stepPlayback(self, direction: int) -> None:
        """To the previous (direction < 0) or next event on the trial's timeline."""
        if self._pb_data is None or not self._trial_player.is_open:
            return
        t = step_target(self._pb_data.ticks, self._trial_player.position(), int(direction))
        if t is not None:
            self.seekPlayback(t)

    @Slot(str, float, float, float, float, "QVariantList", result="QVariantMap")
    def bendRoute(self, key: str, x0: float, y0: float, psi: float, scale: float, pins: Any) -> dict[str, Any]:
        """The placement with single stops moved (``pins``: {t, what, x, y} in map metres): the legs the page
        draws the route with (``route_bend.Leg``) and the times of the stops that were moved."""
        data = self._pb_data if self._pb_data is not None and self._pb_data.key == key else None
        vals = (_f(x0, float("nan")), _f(y0, float("nan")), _f(psi, float("nan")), _f(scale, float("nan")))
        if data is None or not all(math.isfinite(v) for v in vals):
            return {"legs": [], "pinned": []}
        bend = data.bend(vals, _plain(pins))
        movable = [float(s["t"]) for s in data.stops if s["what"] in KNOT_KINDS]
        return {"legs": [g.to_json() for g in bend.legs], "pinned": [t for t in movable if bend.pinned_near(t)[0]]}

    @Slot(str, float, float, float, result="QVariantMap")
    @Slot(str, float, float, float, float, result="QVariantMap")
    @Slot(str, float, float, float, float, "QVariantList", result="QVariantMap")
    def checkPlacement(
        self, key: str, x0: float, y0: float, psi_deg: float, scale: float = 1.0, pins: Any = ()
    ) -> dict[str, Any]:
        """How a placement sits on the map right now (the page asks while the route is moved): generator
        stops inside, the exit-gate mark's distance to the outer wall, the parts of the drawn route that
        leave the outline (index runs into the drawn path) and one plain-language line."""
        vals = (_f(x0, float("nan")), _f(y0, float("nan")), _f(psi_deg, float("nan")), _f(scale, float("nan")))
        geo = self._placement_geo(key) if all(math.isfinite(v) for v in vals) else None
        if geo is None:
            return {"line": "", "level": "none", "outside": [], "gate": {}, "gensIn": 0, "gens": 0}
        *arrays, leave_from = geo
        data = self._pb_data if self._pb_data is not None and self._pb_data.key == key else None
        moved = pins_from(_plain(pins)) if data is not None else ()
        if data is not None and moved:
            res = bent_check(data, data.bend(vals, moved), arrays[0], leave_from=leave_from)
        else:
            res = placement_check(*arrays, *vals, leave_from=leave_from)
        res["gate"] = res["gate"] or {}  # QML: an empty map, never a null
        return res

    def _placement_geo(self, key: str) -> Any:
        geo = self._check_geo.get(key)
        if geo is not None:
            return geo
        import numpy as np

        item = next((r for r in self._s["routes"].get("items", []) if r.get("key") == key), None)
        if item is None:
            return None
        outline = outline_of(self._registry_map(str(item.get("mapId", ""))))
        data = self._pb_data if self._pb_data is not None and self._pb_data.key == key else None
        if data is not None:  # the timed route: exactly the line the page draws, and the player's marks
            path = [(p[0], p[1]) for p in data.path]
            gens = [(s["x"], s["y"]) for s in data.stops if s["what"] == "generator"]
            gates = [(s["x"], s["y"]) for s in data.stops if s["what"] == "exit_gate"]
            gates += [(m["x"], m["y"]) for m in data.marks if m["kind"] == "exit_gate"]
        else:
            path = [(p["x"], p["y"]) for p in item.get("route", [])]
            gens = [(s["x"], s["y"]) for s in item.get("stops", []) if s.get("what") == "generator"]
            gates = [(s["x"], s["y"]) for s in item.get("stops", []) if s.get("what") == "exit_gate"]
        leave = exit_from(data) if data is not None else -1
        geo = (outline, np.array(gens, dtype=float), np.array(gates, dtype=float), np.array(path, dtype=float), leave)
        self._check_geo[key] = geo
        return geo

    def _sync_player(self) -> None:
        """Open the decoder when it may run (page on screen, a trial loaded, no trial in progress),
        close it otherwise - a closed player holds no file and no thread."""
        want = self._pb_active and self._play_allowed and self._pb_data is not None
        if want and not self._trial_player.is_open:
            assert self._pb_data is not None
            self._trial_player.open(self._pb_data, at=self._play_pos)
            self._trial_player.set_speed(self._play_speed)
        elif not want and self._trial_player.is_open:
            self._trial_player.close()
        self._poll_player()

    def _refresh_after_digest(self, state: str) -> None:
        """A digest ENDED: it may have found out why a moved generator was off (and learned spots). Only for a page
        the player is looking at, and never around a trial: a digest held by a loading trial is "waiting", not
        ended, and reading every route then would cost the app its first seconds of it (review 12)."""
        if state == "digesting":
            self._digest_ran = True
        elif state == "idle" and self._digest_ran:
            self._digest_ran = False  # (a page that is not shown asks by itself when it is)
            if self._pb_active and self._play_allowed and self._s["routes"].get("state") in ("ready", "error"):
                self._routes_job(None)

    def _poll_playback(self, mode: str) -> None:
        if self._pb_key and self._pb_data is None:
            got = self._pb_loader.take(self._pb_key)
            if got is not None:
                data, detail = got
                self._pb_data = data
                self._check_geo.pop(self._pb_key, None)
                if data is None:
                    self._set(
                        "playback",
                        {"state": "unavailable", "key": self._pb_key, "detail": detail},
                        self.playbackChanged,
                    )
                else:
                    self._pb_path_t = data.path_t
                    self._set("playback", playback_view(data), self.playbackChanged)
                self._sync_player()
        allowed = mode == "idle"
        if allowed != self._play_allowed:
            self._play_allowed = allowed
            self.playStateChanged.emit()
            self._sync_player()
            if allowed and self._pb_wanted is not None:
                self.openPlayback(*self._pb_wanted)  # what the page asked for while the trial ran
        elif self._trial_player.is_open:
            self._poll_player()

    def _poll_player(self) -> None:
        if self._trial_player.is_open:
            pos, playing, speed = self._trial_player.state()
        else:
            pos, playing, speed = self._play_pos, False, self._play_speed
        pos = round(pos, 2)
        if pos != self._play_pos:
            self._play_pos = pos
            self.playPosChanged.emit()
        if (playing, speed) != (self._playing, self._play_speed):
            self._playing, self._play_speed = playing, speed
            self.playStateChanged.emit()
        frame = self.frame_store.seq if self._trial_player.is_open and self.frame_store.image() is not None else 0
        if frame != self._play_frame:
            self._play_frame = frame
            self.playFrameChanged.emit()
        if self._pb_data is not None:
            self._set("playCursor", cursor_at(self._pb_data, pos, self._pb_path_t), self.playCursorChanged)

    # ---- footage budget (Learning page): settings.learn.keep_media_gb, applied by the next digest's prune
    @Slot(float)
    def setKeepMediaGb(self, gb: float) -> None:
        v = _f(gb, float("nan"))
        if not math.isfinite(v) or not 1.0 <= v <= 1000.0 or v == self._keep_media:
            return
        self._keep_media = v
        self._app.settings.learn.keep_media_gb = v
        digest = getattr(self._app, "digest", None)
        if digest is not None and hasattr(digest, "keep_media_gb"):
            digest.keep_media_gb = v  # the running learn service prunes against it from its next digest on
        self.request_save()  # written from the app's settings in memory, never by editing the file
        self.keepMediaChanged.emit()

    def _routes_job(self, action: Any) -> None:
        if not self._routes.begin(is_action=action is not None):
            return  # a refresh is already on its way
        if action is not None:
            cur = dict(self._s["routes"])
            cur["busy"] = True
            self._set("routes", cur, self.routesChanged)
        self._run(self._routes.run, action, name="ui.routes")  # the job object, not a bound bridge method

    @staticmethod
    def _run(fn: Any, *args: Any, name: str) -> None:
        threading.Thread(target=fn, args=args, name=name, daemon=True).start()

    @Slot()
    def _save_settings(self) -> None:
        from ..config.settings import save_settings

        try:
            save_settings(self._app.settings)
        except OSError:
            log.exception("could not save the UI settings")

    def flush(self) -> None:
        """Write pending settings now (app shutdown). Also stops a trial playback (its decoder thread
        and open video file)."""
        self._pb_active = False
        self._trial_player.close()
        if self._save_timer.isActive():
            self._save_timer.stop()
            self._save_settings()

    @Slot(bool)
    def setLearn(self, on: bool) -> None:
        """Learn / Normal switch. ``App.set_learn`` saves settings and opens or closes the media
        recorder (file I/O, thread joins), so it runs off the Qt thread; the card follows the
        snapshot on the next refresh."""
        threading.Thread(target=self._app.set_learn, args=(bool(on),), name="ui.set_learn", daemon=True).start()
