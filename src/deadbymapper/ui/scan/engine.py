"""The live scan's worker (M17; contract ``perception/view_scan.py``, drawing ``perception/scan_ground.py``).

A plain object with ONE daemon thread at below-normal priority - never the Qt thread, never the bus thread, and it
holds no QObject (CLAUDE.md: a worker holding the bridge crashes Qt). The bridge hands it plain values from its
refresh tick (``set_inputs``) and polls ``latest`` for the newest drawing.

Work happens only while ``active`` (the Live page shows, the dashboard is not minimised, the player's own trial runs,
own camera, ``ui.scan_view`` on). Otherwise the thread sleeps on an event and computes nothing. When the trial context
ends (``keep`` false: trial over, map cleared, switched off, not the own trial, a new route segment) everything is
dropped: the floor memory and the last drawing (contract rule 2). Nothing is written anywhere.
"""

from __future__ import annotations

import logging
import sys
import threading
import time
from collections.abc import Callable, Hashable
from dataclasses import dataclass
from typing import Any

import numpy as np

from ...perception.scan_ground import ScanFrame, ScanRenderer, trial_picture
from ...perception.view_scan import MAX_AGE_S, ViewCamera

log = logging.getLogger(__name__)

RATE_HZ = 8.0  # MEASURED 6-12 ms per view (12 under load): 8/s stays under 10 % of one core
SIZE_MIN, SIZE_MAX = (160, 100), (640, 400)  # larger is scaled by Qt: the budget wins over device pixels


@dataclass(frozen=True, slots=True)
class ScanInputs:
    active: bool = False  # compute now
    keep: bool = False  # the trial context is valid (otherwise: drop everything)
    context: Hashable = None  # trial / map / segment: a change drops the memory
    pose: tuple[float, float, float] | None = None  # route frame x, y (m), heading (deg)
    remember: bool = True  # False while interacting: the own character stands still in view, not floor
    size: tuple[int, int] = (512, 320)


def _below_normal() -> None:
    if sys.platform == "win32":
        try:
            import ctypes

            k32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
            k32.SetThreadPriority(k32.GetCurrentThread(), -1)  # THREAD_PRIORITY_BELOW_NORMAL
        except Exception:  # a priority we cannot set is not a reason to fail
            log.debug("scan: below-normal priority not set", exc_info=True)


class ScanEngine:
    """``frames()`` returns the newest client frame ``(ts_ns, bgr)`` or None; ``name_rects(w, h)`` the client
    fractions where names can stand (empty = unknown: nothing is drawn, fail closed)."""

    def __init__(
        self,
        frames: Callable[[], tuple[int, np.ndarray] | None],
        name_rects: Callable[[int, int], tuple[tuple[float, float, float, float], ...]],
        camera: ViewCamera,
        name_key: Callable[[], Hashable] = lambda: None,
        *,
        now_ns: Callable[[], int] = time.monotonic_ns,
        bg_bgr: tuple[int, int, int] = (20, 18, 16),
        rate_hz: float = RATE_HZ,
    ) -> None:
        self._frames = frames
        self._name_rects = name_rects
        self._name_key = name_key  # what the name rects depend on besides the size (the HUD scale)
        self._now_ns = now_ns
        self._renderer = ScanRenderer(camera, bg_bgr)
        self._period = 1.0 / max(1.0, rate_hz)
        self._lock = threading.Lock()
        self._inputs = ScanInputs()
        self._context: Hashable = None
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._out: ScanFrame | None = None
        self.seq = 0
        self.views = 0
        self.cpu_s = 0.0  # thread CPU time spent drawing (MEASURED by time.thread_time)
        self._rects_key: object = None
        self._rlock = threading.Lock()  # held by the worker while it renders; the Qt thread only TRIES it
        self._clear_owed = False  # a drop that found the worker rendering: the worker clears right after
        self._gen = 0  # bumped by every drop: a render begun before it is thrown away
        self._camera_owed: ViewCamera | None = None
        self._failed: Hashable = object()  # the context in which drawing failed (latched, logged once)
        self._rects: tuple[tuple[float, float, float, float], ...] = ()

    # ---- Qt side (plain values in, plain values out)
    def set_inputs(self, inp: ScanInputs) -> None:
        drop = False
        with self._lock:
            self._inputs = inp
            if not inp.keep or inp.context != self._context:
                drop = self._out is not None or self._context is not None
                self._context = inp.context if inp.keep else None
        if drop or not inp.keep:
            self._drop()
        if inp.active and inp.keep:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="scan-view", daemon=True)
                self._thread.start()
            self._wake.set()
        else:
            self._wake.clear()
            self._drop_drawing()  # rule 3: no picture stays on screen while nothing is computed

    def latest(self) -> tuple[int, ScanFrame | None]:
        with self._lock:
            return self.seq, self._out

    def set_camera(self, camera: ViewCamera) -> None:
        """A FOV read later reaches the drawing (N3); applied by the worker before its next view."""
        if camera != self._renderer.cam:
            self._camera_owed = camera

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        t = self._thread
        if t is not None:
            t.join(timeout=1.0)
        self._drop()

    @property
    def remembered_cells(self) -> int:
        return 0 if self._clear_owed else self._renderer.memory.cells

    # ---- worker
    def _drop(self) -> None:
        """Memory and drawing go. The Qt thread never waits for a render (F3): if the worker is drawing, it clears the
        memory itself right after, and the view it was making is thrown away (``_gen``)."""
        with self._lock:
            self._gen += 1
            if self._out is not None:
                self._out = None
                self.seq += 1
        if self._rlock.acquire(blocking=False):
            try:
                if self._renderer.memory.started:
                    self._renderer.clear()
                self._clear_owed = False
            finally:
                self._rlock.release()
        else:
            self._clear_owed = True

    def _drop_drawing(self) -> None:
        with self._lock:
            if self._out is not None:
                self._out = None
                self.seq += 1

    def _run(self) -> None:
        _below_normal()
        while not self._stop.is_set():
            if not self._wake.wait(timeout=0.5):
                continue
            t0 = time.monotonic()
            c0 = time.thread_time()
            try:
                self.step()
            except Exception:  # a drawing must never take the app down: latched for this context, logged once (F4)
                with self._lock:
                    ctx = self._context
                if ctx != self._failed:
                    log.exception("scan view failed - off until the next trial / map")
                self._failed = ctx
                self._drop_drawing()
            self.cpu_s += time.thread_time() - c0
            rest = self._period - (time.monotonic() - t0)
            if rest > 0:
                self._stop.wait(rest)

    def step(self) -> bool:
        """One view (also called directly by tests and offline renders). True when something was drawn."""
        with self._lock:
            inp, gen, ctx = self._inputs, self._gen, self._context
        if not (inp.active and inp.keep) or ctx == self._failed:
            return False
        got = self._frames()
        pic = None
        if got is not None:
            ts_ns, bgr = got
            if (self._now_ns() - ts_ns) / 1e9 <= MAX_AGE_S and bgr is not None and bgr.ndim == 3:
                h, w = bgr.shape[:2]
                key = (w, h, self._name_key())
                if self._rects_key != key:  # a HUD scale read later reaches the masks (N3)
                    self._rects_key, self._rects = key, tuple(self._name_rects(w, h))
                if self._rects:  # names unknown: fail closed, no picture
                    pic = trial_picture(bgr, self._rects)
        if pic is None and self._renderer.memory.cells == 0:
            self._drop_drawing()  # the last picture is older than MAX_AGE_S now
            return False
        x, y, hd = inp.pose if inp.pose is not None else (0.0, 0.0, 0.0)
        w, h = fit_size(inp.size)
        with self._rlock:  # render OUTSIDE the state lock: the Qt thread never waits for it (F3)
            if self._clear_owed:
                self._renderer.clear()
                self._clear_owed = False
            cam = self._camera_owed
            if cam is not None:
                self._camera_owed = None
                self._renderer.set_camera(cam)
            frame = self._renderer.render(
                pic, x, y, hd, self._now_ns() / 1e9, (w, h), remember=inp.pose is not None and inp.remember
            )
            if self._clear_owed:  # dropped while we drew: nothing of this view stays
                self._renderer.clear()
                self._clear_owed = False
        with self._lock:
            if gen != self._gen or not (self._inputs.active and self._inputs.keep):
                return False  # dropped or switched off while we drew
            self._out = frame
            self.seq += 1
            self.views += 1
        return True


def fit_size(size: tuple[int, int]) -> tuple[int, int]:
    """The drawing's size for an item of ``size`` device px: the SAME aspect, at most ``SIZE_MAX`` (Qt scales the
    rest uniformly - never stretched)."""
    w, h = max(1, int(size[0])), max(1, int(size[1]))
    k = min(1.0, SIZE_MAX[0] / w, SIZE_MAX[1] / h)
    return max(SIZE_MIN[0] // 2, int(round(w * k))), max(SIZE_MIN[1] // 2, int(round(h * k)))


def scan_view_dict(state: str, frame: ScanFrame | None, seq: int, source: str = "ground") -> dict[str, Any]:
    """What QML binds to (``bridge.scanView``). ``state``: off | idle | paused | live."""
    d: dict[str, Any] = {"state": state, "seq": 0, "source": source}
    if frame is not None and state == "live":
        d.update(seq=seq, px=round(frame.player_u, 4), py=round(frame.player_v, 4), live=frame.live)
    return d
