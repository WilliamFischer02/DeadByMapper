"""The bridge's side of the live scan: decides from plain snapshot values whether the worker may compute (gating of
contract rule 1), hands it the pose, and says what the Live page shows. A plain object - no QObject."""

from __future__ import annotations

import logging
import math
from typing import Any

from ...core.events import PlayerStatus, Role
from ...perception.view_scan import ViewCamera
from .. import around as ar
from .engine import ScanEngine, ScanInputs, scan_view_dict

log = logging.getLogger(__name__)
OWN_CAMERA = (PlayerStatus.HEALTHY, PlayerStatus.INJURED)  # rule 1: the camera is the player's


def norm_scan(v: Any) -> str:
    return "on" if v == "on" else "off"


class ScanControl:
    def __init__(self, app: Any) -> None:
        self._app = app
        self.engine: ScanEngine | None = None
        self.shown = False  # the Live page shows the view and the dashboard is not minimised (from QML)
        self.size = (512, 320)
        self.view: dict[str, Any] = scan_view_dict("idle", None, 0)
        self._why = ""

    def _frames(self) -> tuple[int, Any] | None:
        mb = getattr(getattr(self._app, "capture", None), "mailbox", None)
        f = mb.peek() if mb is not None else None  # the perception workers' read counters stay theirs
        return None if f is None else (int(f.ts_ns), f.image)

    def _hud_scales(self) -> tuple[float, ...]:
        """The HUD scale the names are masked for: the one READ from the game's settings, or every scale when it is
        assumed (F5, like playback.recorded_hud_scales)."""
        per = getattr(self._app, "perception", None)
        hud = getattr(per, "hud_scale", None)
        if not hud or getattr(per, "settings_note", ""):
            return ()
        return (float(hud),)

    def _name_rects(self, w: int, h: int) -> tuple[tuple[float, float, float, float], ...]:
        from ..playback import name_mask_rects

        return name_mask_rects(w, h, self._hud_scales())

    def _camera(self) -> ViewCamera:
        from ...app import _fov

        return ViewCamera(hfov_deg=_fov(getattr(self._app, "_game_settings", None) or {}))

    def _engine(self) -> ScanEngine:
        if self.engine is None:
            from .. import theme as th

            bg = th.theme(self._app.settings.ui.palette).get("bg", "#101214")
            h = str(bg).lstrip("#")[-6:]
            rgb = (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)) if len(h) == 6 else (16, 18, 20)
            self.engine = ScanEngine(
                self._frames,
                self._name_rects,
                self._camera(),
                name_key=self._hud_scales,
                now_ns=self._app.clock.now_ns,
                bg_bgr=rgb[::-1],
            )
        return self.engine

    def tick(self, m: Any, mode: str) -> tuple[dict[str, Any], int]:
        """Per refresh (Qt thread). Returns (view dict, drawing seq)."""
        on = norm_scan(getattr(self._app.settings.ui, "scan_view", "off")) == "on"
        in_trial = (
            mode == "match"
            and bool(getattr(m, "own_trial", False))
            and bool(getattr(m, "began_on_screen", False))  # F1: not found running, not a spectate, not by hand
            and getattr(m, "role", None) == Role.SURVIVOR  # F2
        )
        screen_ok = getattr(m, "screen", "") == "in_match_survivor"  # F1: the LATEST reading is the trial itself
        own_cam = getattr(m, "player_status", None) in OWN_CAMERA
        keep = on and in_trial
        active = keep and own_cam and screen_ok and self.shown
        why = next(
            (
                w
                for w, bad in (
                    ("off", not on),
                    ("not in a trial", mode != "match"),
                    ("not the own trial", not getattr(m, "own_trial", False)),
                    ("trial did not begin on screen", not getattr(m, "began_on_screen", False)),
                    ("not a survivor", getattr(m, "role", None) != Role.SURVIVOR),
                    ("screen " + str(getattr(m, "screen", "")), not screen_ok),
                    ("camera not the player's", not own_cam),
                    ("not on screen", not self.shown),
                )
                if bad
            ),
            "drawing",
        )
        if why != self._why:  # the reason only, never a pixel (contract rule 2)
            log.info("scan view: %s", why)
            self._why = why
        if self.engine is None and not active:
            state = "off" if not on else "idle" if not in_trial else "paused"
            return scan_view_dict(state, None, 0), 0
        eng = self._engine()
        eng.set_camera(self._camera())  # a FOV read later reaches the drawing (N3)
        rp = ar.route_pose(getattr(m, "pose", None))
        pose = None
        if rp is not None and math.isfinite(rp[2]) and rp[2] >= 0:
            pose = (rp[0], rp[1], rp[2])
        mp = getattr(m, "map", None)
        ctx = (getattr(mp, "id", None), int(getattr(m, "segment", 0) or 0))
        remember = getattr(m, "active_interaction", None) is None
        eng.set_inputs(ScanInputs(active=active, keep=keep, context=ctx, pose=pose, size=self.size, remember=remember))
        seq, frame = eng.latest()
        state = "off" if not on else "idle" if not in_trial else "live" if frame is not None else "paused"
        return scan_view_dict(state, frame, seq), seq

    def stop(self) -> None:
        if self.engine is not None:
            self.engine.stop()
