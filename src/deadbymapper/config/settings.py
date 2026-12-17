"""User settings (persisted to ``user_dir()/settings.json``). Pydantic-validated, forward-compatible:
unknown keys are ignored and missing keys take defaults, so old files keep loading."""

from __future__ import annotations

import json
import logging
import os
import threading
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from .paths import user_dir

log = logging.getLogger(__name__)


class _Base(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)


class InputSettings(_Base):
    # Mouse yaw calibration: degrees of in-game camera yaw per raw mouse count (survivor camera).
    # None = uncalibrated -> run the 360 deg calibration wizard (docs/LOCALIZATION.md).
    survivor_deg_per_count: float | None = None


class CaptureSettings(_Base):
    capture_fps: float = 30.0  # frames delivered into the FrameMailbox (WGC pacing)
    perception_fps: float = 10.0  # screen perception rate (state check every frame, OCR scheduled inside)
    analysis_width: int = 960  # frames are downscaled to this width for CV


class AudioSettings(_Base):
    enabled: bool = True
    mode: str = "auto"  # "process" (DBD only) | "device" (system loopback) | "auto"
    device_name: str | None = None
    use_visual_heart: bool = True  # read DBD's Visual Terror Radius heart when it is enabled in-game


class LocalizationSettings(_Base):
    n_particles: int = 4000
    tick_hz: float = 60.0
    # The player's own habit, switched on by the player (docs/LOCALIZATION.md "wall first"): at the start
    # of a trial they walk to the nearest OUTER wall and often follow it to their first generator. With it
    # on, the first time the player is stopped by something before the first generator counts as the outer
    # wall - softly (they do not always do it). Off: nothing is assumed.
    wall_first: bool = False


class UiSettings(_Base):
    # Overlay pane position (top-left, logical px); None = top-right corner of the primary screen.
    pane_x: int | None = None
    pane_y: int | None = None
    pane_size: int = 360
    # When the minimap pane is shown: "auto" (loading -> trial -> scoreboard), "on" (always, e.g. to
    # position it), "off" (never). Plain strings: an unknown value falls back to the default in the UI
    # instead of invalidating the whole settings file.
    pane_mode: str = "auto"
    # "overlay": frameless, always on top, click-through, never takes focus (the default).
    # "window": a normal window with a title bar (another monitor), resizable, not on top.
    pane_window: str = "overlay"
    # The dashboard during a DETECTED trial: stays open (the owner, 2026-12-14: "it's good having the
    # actual program pane open while I play in case I need to fix the selected map") or is hidden so that
    # only the minimap remains (their earlier wish, the behaviour until then). It is never raised or
    # focused by a trial either way.
    dashboard_in_trial: bool = True
    # Window-mode geometry, kept apart from the overlay's (logical px; None = not placed yet).
    window_x: int | None = None
    window_y: int | None = None
    window_w: int | None = None
    window_h: int | None = None
    # Pane glass: header/footer alpha (the map viewport is lighter still); 0.4-1.0, dashboard slider.
    pane_opacity: float = 0.8
    click_through: bool = True
    palette: str = "okabe_ito"  # colour-blind-safe default
    # Map detail drawn from NUMBERS (never anybody's picture). Plain strings like pane_mode.
    # Callouts: "clock" (1-12 around the edge, the community standard), "zones" (3 x 3 keypad), "off".
    map_callouts: str = "clock"
    # The 16 m tile lattice and the reference squares of the tile grid (main building M, shack S, maze
    # tiles): one published arrangement, drawn as reference (dashed, dim) - never as a claim about the trial.
    map_tiles: bool = True
    # The pane zooms in (1.6x, centred on the dot) while a LOCKED dot is shown (docs/UI_DESIGN.md "Zoom on lock").
    lock_zoom: bool = True
    routes_hint_done: bool = False  # the Routes page's first-use hint was followed or put away once
    # How the map is drawn on the Maps page and the pane: "3d" (seen from the south, tilted; our own meshes,
    # docs/UI_DESIGN.md "3-D map") or "2d" (top-down). A plain string like pane_mode: an unknown value is "3d"
    # in the UI and never invalidates the settings file; a file that says "2d" keeps it.
    map_view: str = "3d"
    # What the pane centres on in a trial while the position is not LOCKED: "you" (the "around you" view - your
    # own trail and finds in the route frame, the published map as a small inset; docs/UI_DESIGN.md) or "map"
    # (the map as before, its soft area). LOCKED always shows the map. A plain string: anything else is "you".
    pane_center: str = "you"
    # The live "scan" on the Live page: the own picture laid onto the ground around the player (perception/view_scan.py,
    # memory only). "on" | "off"; a plain string: anything else is "off".
    scan_view: str = "on"
    # Where its depth comes from: "ground" (flat floor, no model) or "model" (needs the depth model file; falls back
    # to "ground" without it). A plain string: anything else is "ground".
    scan_depth: str = "ground"
    # The dashboard window's own geometry (logical px; None = not placed yet: Qt's default size, centred).
    # Fitted to the screens on restore (ui/dashboard_window.py). Not the pane's window_x/y/w/h above.
    dashboard_x: int | None = None
    dashboard_y: int | None = None
    dashboard_w: int | None = None
    dashboard_h: int | None = None


class LearnSettings(_Base):
    """Learn mode (docs/LEARNING.md): record the game picture + sound of each session next to the
    events, digest them into the knowledge base between trials, then prune the raw media."""

    enabled: bool = False
    video_width: int = 1280  # recorded (and analysed) frame width
    video_fps: float = 15.0
    auto_digest: bool = True  # digest a finished session in the background
    keep_media_gb: float = 10.0  # raw video/audio budget (about 20 trials); placed, then oldest sessions go first
    keep_extracted_gb: float = 15.0  # what stays when a video goes: evidence, small pictures, events (its own limit)


class Settings(_Base):
    schema_version: int = 1
    input: InputSettings = Field(default_factory=InputSettings)
    capture: CaptureSettings = Field(default_factory=CaptureSettings)
    audio: AudioSettings = Field(default_factory=AudioSettings)
    localization: LocalizationSettings = Field(default_factory=LocalizationSettings)
    ui: UiSettings = Field(default_factory=UiSettings)
    learn: LearnSettings = Field(default_factory=LearnSettings)
    record_sessions: bool = False


def settings_path() -> Path:
    return user_dir() / "settings.json"


def load_settings(path: Path | None = None) -> Settings:
    path = path or settings_path()
    if not path.exists():
        return Settings()
    try:
        return Settings.model_validate(json.loads(path.read_text(encoding="utf-8")))
    except Exception:
        log.exception("settings.json unreadable - using defaults (file kept as settings.bad.json)")
        path.replace(path.with_suffix(".bad.json"))
        return Settings()


_SAVE_LOCK = threading.Lock()


def save_settings(settings: Settings, path: Path | None = None) -> None:
    """Atomic and serialised: the UI saves from several worker threads (slider, learn switch, turn rate)."""
    path = path or settings_path()
    with _SAVE_LOCK:
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)
