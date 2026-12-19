"""The background recorder: ``DeadByMapper.exe --recorder``.

Records the player's runs while the app is closed or being rebuilt: the live sensors and learn-mode
recording exactly as the app does them (picture with the name column blacked out, the GAME's sound
from process loopback only, gated input incl. the F9 / F10 / F8 / F6 marks, one session per trial, the
5 GB disk floor, the thin menu trail) into the normal recordings folder. No window, no digest (the app
digests these sessions later, and applies its media budget to them), and it never reads settings.json
for writing: recording is on because it is the recorder, whatever ``learn.enabled`` says.

Never two live copies on one user folder (core/single_instance.py):

* No game running -> nothing runs but a process-name check every few seconds; the live lock is NOT
  held, so the app starts as if the recorder were not there.
* Game running, app running -> the app holds the lock; the recorder waits (one lock probe per check).
* Game running, app closed -> the recorder takes the lock and records.
* The app is started while the recorder records -> the launch finds the lock taken and leaves
  ``show.request`` (every build does that, also one that knows nothing of the recorder). The recorder
  sees it within ``poll_hold_s``, closes its session (video segment, WAV, indexes, events), lets go of
  the lock and leaves the file; the launch takes the lock and starts normally. Measured: well under
  the 4 s an old build waits. What is lost in a running trial: the trial is split in two sessions with a
  gap of the app's start-up (a few seconds), and the app records the rest only if ITS Learn mode is on.
* The app closes -> the recorder takes over at its next check.
* ``recorder.stop`` in the user folder (scripts/recorder.ps1 stop) -> clean exit. Never a kill.

Its locks fail CLOSED (a lock Windows will not give it - e.g. an elevated app holds it - is not its own),
it never writes the app's HUD calibration (``CalibrationStore.process_readonly``), never deletes anything,
and pauses while the recordings folder is over ``learn.keep_media_gb`` + 10 GB (only the app prunes).

What it is doing is in ``recorder.status.json`` (``--recorder --status`` prints it), its log is
``logs/recorder.log``, and the app writes one line about it into its own log when it starts.
"""

from __future__ import annotations

import contextlib
import json
import logging
import os
import shutil
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from . import __version__, buildinfo
from .core.single_instance import (
    RECORDER_STATUS,
    RECORDER_STOP,
    SHOW_REQUEST,
    InstanceLock,
    acquire_retrying,
    mutex_exists,
    mutex_name,
    read_recorder_status,
)

log = logging.getLogger("deadbymapper.recorder")

DRY_ENV = "DBM_RECORDER_DRY"  # tests and the build check only: no sensors, a synthetic picture (see DryHost)
DRY_GAME_FILE = "dry.game"  # in dry mode "the game runs" while this file exists in the user folder
SHOW_FRESH_S = 20.0  # a show.request older than this belongs to no waiting launch (they wait 15 s at most)
ERROR_RETRY_S = 30.0  # the live pipeline failed to start: try again this much later, never in a tight loop
BUDGET_SLACK_GB = 10.0  # pause above the player's footage budget + this (only the app prunes and tidies)
BUDGET_CHECK_S = 300.0  # the recordings folder is measured this rarely (one directory walk)
NO_PICTURE_S = 30.0  # no stored frame for this long while the game is in front: say so

STATE_TEXT = {
    "starting": "starting",
    "waiting_for_game": "waiting for Dead by Daylight",
    "waiting_for_app": "the app is running (it records only if its Learn mode is on) - taking over when it closes",
    "recording": "recording",
    "handing_over": "handing over to the app",
    "stopping": "stopping",
    "stopped": "stopped",
    "error": "the live pipeline failed to start - trying again shortly",
    "paused_budget": "paused: the recordings folder is over your footage budget + 10 GB - start the app once "
    "so it can learn from and tidy the sessions; recording resumes by itself",
}


class Host(Protocol):
    """What the recorder runs while it holds the lock (the live app without a window, or the dry stand-in)."""

    def start(self) -> None: ...
    def end_recording(self) -> None: ...
    def stop(self) -> None: ...
    def info(self) -> dict[str, Any]: ...


HostFactory = Callable[[Callable[[], bool]], Host]


# --------------------------------------------------------------------------- the game, the settings
def game_running() -> bool:
    """Is Dead by Daylight running? Process NAMES only (no handle to any process, docs/FAIR_PLAY.md)."""
    import psutil

    from .gamelink.process_watcher import DBD_EXE_NAMES

    names = {n.lower() for n in DBD_EXE_NAMES}
    for p in psutil.process_iter(["name"]):
        name = p.info.get("name") or ""
        if name.lower() in names:
            return True
    return False


def read_settings_readonly() -> Any:
    """The player's settings for capture / audio / learn sizes, READ ONLY: an unreadable file means
    defaults and stays where it is (``load_settings`` would move it aside - a write). Never saved."""
    from .config.settings import Settings, settings_path

    path = settings_path()
    settings = Settings()
    if path.exists():
        try:
            settings = Settings.model_validate(json.loads(path.read_text(encoding="utf-8")))
        except Exception:
            log.warning("settings.json unreadable - recording with the default settings (file left alone)")
    settings.record_sessions = False  # an explicit --record session is the app's business
    settings.learn.auto_digest = False
    return settings


def recordings_bytes(root: Path) -> int:
    """Bytes in the session folders (one level deep): what the media budget is about. Never raises."""
    total = 0
    try:
        sessions = list(os.scandir(root))
    except OSError:
        return 0
    for d in sessions:
        try:
            if not d.is_dir():
                continue
            for f in os.scandir(d.path):
                with contextlib.suppress(OSError):
                    if f.is_file():
                        total += f.stat().st_size
        except OSError:
            continue
    return total


# --------------------------------------------------------------------------- hosts
class AppHost:
    """The live app without a window: every sensor, perception (for the menu thinning and the per-trial
    sessions), learn-mode recording; no digest, no settings writes (``App(recorder=True)``)."""

    def __init__(self, gate: Callable[[], bool]) -> None:
        from .app import App
        from .capture.regions import CalibrationStore
        from .core.events import KeyEvent

        # The per-PC HUD calibration is the app's: read it, never write it (also not after a hand-over).
        CalibrationStore.process_readonly = True
        self.app = App("live", read_settings_readonly(), learn=True, recorder=True)
        self.app.record_gate = gate
        self._keys = 0
        self._keys_session = ""
        self.app.bus.subscribe(KeyEvent, self._on_key)

    def _on_key(self, _e: Any) -> None:  # bus thread: count only (gated keys - input/privacy.py)
        self._keys += 1

    def start(self) -> None:
        self.app.start()

    def end_recording(self) -> None:
        self.app.end_recording()

    def stop(self) -> None:
        self.app.stop()

    def info(self) -> dict[str, Any]:
        app = self.app
        view = app.learn_view()
        media = app.media
        stats = media.stats() if media is not None else None
        if view.session != self._keys_session:  # key events of THIS session
            self._keys_session, self._keys = view.session, 0
        win = app._win
        return {
            "session": view.session,
            "recorded_min": view.recorded_min,
            "paused": view.paused,
            "in_trial": app._trial_in_progress(),
            "frames": stats.frames if stats else 0,
            "sound_s": round(stats.audio_s, 1) if stats else 0.0,
            "key_events": self._keys,
            "foreground": bool(win is not None and win.focused and win.hwnd),
        }


class DryHost:
    """``DBM_RECORDER_DRY=1`` - tests and the build check only, and only with a throw-away
    ``DBM_USER_DIR``: no sensor at all (nothing looks at the game), a synthetic grey picture and a tone go
    through the REAL SessionRecorder + MediaRecorder, so a hand-over's file finalisation is exercised in
    the frozen exe too."""

    def __init__(self, gate: Callable[[], bool]) -> None:
        from .core.bus import EventBus
        from .core.clock import MonotonicClock

        self.gate = gate
        self.clock = MonotonicClock()
        self.bus = EventBus(name="dry")
        self._lock = threading.Lock()
        self._feed_stop = threading.Event()
        self._feeder: threading.Thread | None = None
        self.recorder: Any = None
        self.media: Any = None

    def start(self) -> None:
        from .capture.base import FrameMailbox
        from .recording.media import MediaRecorder
        from .recording.recorder import SessionRecorder

        self.bus.start()
        with self._lock:
            if not self.gate():
                return
            self.recorder = SessionRecorder(
                notes="mode=live", meta={"mode": "live", "learn": True, "recorder": True, "dry": True}
            )
            self.recorder.attach(self.bus)
            self.mailbox = FrameMailbox()
            self.media = MediaRecorder(
                self.bus,
                self.clock,
                self.recorder.dir,
                self.mailbox,
                fps=15.0,
                max_width=320,
                audio_allowed=lambda: True,
                mask=((0.0, 0.0, 0.1, 0.1),),
            )
            self.media.start()
        self._feeder = threading.Thread(target=self._feed, name="dry.feed", daemon=True)
        self._feeder.start()

    def _feed(self) -> None:
        import numpy as np

        from .capture.frame import Frame

        t = np.arange(800, dtype=np.float32) / 16_000.0
        tone = (0.2 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32)
        i = 0
        while not self._feed_stop.wait(0.05):
            media = self.media
            if media is None:
                return
            now = self.clock.now_ns()
            self.mailbox.put(Frame(ts_ns=now, image=np.full((180, 320, 3), 40 + i % 100, np.uint8)))
            media.audio_tap(tone, 16_000, now)
            i += 1

    def end_recording(self) -> None:
        self._feed_stop.set()
        if self._feeder is not None:
            self._feeder.join(timeout=2.0)
        with self._lock:
            media, self.media = self.media, None
            recorder, self.recorder = self.recorder, None
        if media is not None:
            media.stop()
        if recorder is not None:
            recorder.close()

    def stop(self) -> None:
        self.end_recording()
        self.bus.stop()

    def info(self) -> dict[str, Any]:
        media, recorder = self.media, self.recorder
        frames = media.stats().frames if media is not None else 0
        return {
            "session": recorder.dir.name if recorder is not None else "",
            "recorded_min": round(frames / 15.0 / 60.0, 2),
            "paused": "",
            "in_trial": False,
            "frames": frames,
            "sound_s": round(media.stats().audio_s, 1) if media is not None else 0.0,
            "key_events": 0,
            "foreground": False,
        }


# --------------------------------------------------------------------------- the runner
class BackgroundRecorder:
    def __init__(
        self,
        user_dir: Path,
        *,
        host_factory: HostFactory,
        is_game_running: Callable[[], bool] = game_running,
        lock: InstanceLock | None = None,
        poll_idle_s: float = 3.0,
        poll_hold_s: float = 0.1,
        game_check_s: float = 3.0,
        status_every_s: float = 5.0,
        after_handover_s: float = 5.0,
        budget_gb: Callable[[], float | None] | None = None,
        budget_check_s: float = BUDGET_CHECK_S,
        no_picture_s: float = NO_PICTURE_S,
    ) -> None:
        self.user_dir = Path(user_dir)
        self.host_factory = host_factory
        self.is_game_running = is_game_running
        # fail CLOSED: a lock the operating system cannot give us is not ours (an elevated app holds it)
        self.lock = lock or InstanceLock(self.user_dir, fail_open=False)
        self.budget_gb = budget_gb
        self.budget_check_s = budget_check_s
        self.no_picture_s = no_picture_s
        self._budget_next = 0.0
        self._over: tuple[float, float] | None = None  # (folder GB, limit GB) when over the limit
        self._game_failing = False
        self.poll_idle_s = poll_idle_s
        self.poll_hold_s = poll_hold_s
        self.game_check_s = game_check_s
        self.status_every_s = status_every_s
        self.after_handover_s = after_handover_s
        self._stop = threading.Event()
        self._gate_lock = threading.Lock()
        self._closing = False
        self._reason = ""
        self._host: Host | None = None
        self._done = threading.Event()
        self._status_lock = threading.Lock()
        self.state = "starting"
        self.detail = ""
        self.holds_lock = False
        self._since = time.time()
        self._written = 0.0
        self._info: dict[str, Any] = {}
        self.sessions_started = 0
        self.handovers = 0
        self.last_handover: dict[str, Any] | None = None

    # ------------------------------------------------------------------ requests
    def request_stop(self) -> None:
        self._stop.set()

    def stop_requested(self) -> bool:
        if not self._stop.is_set() and (self.user_dir / RECORDER_STOP).exists():
            log.info("stop requested through %s", RECORDER_STOP)
            self._stop.set()
        return self._stop.is_set()

    def _show_age(self) -> float | None:
        """Age in seconds of a waiting launch's ``show.request``; None when there is none. A stale one
        (its launch is long gone) is removed - it would hand the lock over again and again."""
        path = self.user_dir / SHOW_REQUEST
        try:
            age = time.time() - path.stat().st_mtime
        except OSError:
            return None
        if age > SHOW_FRESH_S:
            with contextlib.suppress(OSError):
                path.unlink()
            return None
        return max(age, 0.0)

    # ------------------------------------------------------------------ status
    def _set_state(self, state: str, detail: str = "", *, force: bool = False, unless_closing: bool = False) -> None:
        """``unless_closing``: not once the hand-over has begun (a late "recording" over "handing over")."""
        with self._status_lock:
            if unless_closing and self._closing:
                return
            changed = state != self.state or detail != self.detail
            if changed:
                self._since = time.time()
                log.info("recorder: %s%s", STATE_TEXT.get(state, state), f" ({detail})" if detail else "")
            self.state, self.detail = state, detail
            if changed or force or time.monotonic() - self._written >= self.status_every_s:
                self._write_status()

    def _write_status(self) -> None:
        free_gb = None
        with contextlib.suppress(OSError):
            free_gb = round(shutil.disk_usage(self.user_dir).free / 1e9, 1)
        doc = {
            "pid": os.getpid(),
            "version": __version__,
            "build": buildinfo.commit(),
            "exe": sys.executable,
            "frozen": bool(getattr(sys, "frozen", False)),
            "state": self.state,
            "state_text": STATE_TEXT.get(self.state, self.state) + (f" ({self.detail})" if self.detail else ""),
            "detail": self.detail,
            "holds_lock": self.holds_lock,
            "since_unix": round(self._since, 1),
            "updated_unix": round(time.time(), 1),
            "session": self._info.get("session", "") if self.holds_lock else "",
            "recorded_min": self._info.get("recorded_min", 0.0) if self.holds_lock else 0.0,
            "in_trial": bool(self._info.get("in_trial")) if self.holds_lock else False,
            "paused": self._info.get("paused", "") if self.holds_lock else "",
            "frames": int(self._info.get("frames", 0)) if self.holds_lock else 0,
            "key_events": int(self._info.get("key_events", 0)) if self.holds_lock else 0,
            "sound_s": float(self._info.get("sound_s", 0.0)) if self.holds_lock else 0.0,
            "free_gb": free_gb,
            "sessions_started": self.sessions_started,
            "handovers": self.handovers,
            "last_handover": self.last_handover,
        }
        path = self.user_dir / RECORDER_STATUS
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        try:
            tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
        except OSError:
            return
        # Whole or not at all: a reader never sees half a file. Windows refuses to replace a file that a
        # reader holds open this instant (the app, the script, --status): a few quick tries, and if they
        # all fail ``_written`` stays old, so the next state call writes again.
        for attempt in range(10):
            try:
                tmp.replace(path)
                self._written = time.monotonic()
                return
            except OSError:
                time.sleep(0.01 * (attempt + 1))
        with contextlib.suppress(OSError):
            tmp.unlink()

    # ------------------------------------------------------------------ main loop
    def run(self) -> int:
        with contextlib.suppress(OSError):
            (self.user_dir / RECORDER_STOP).unlink()  # an old request must not stop the copy being started
        log.info(
            "DeadByMapper %s background recorder started (pid %d, user folder %s)",
            buildinfo.label(),
            os.getpid(),
            self.user_dir,
        )
        try:
            while not self.stop_requested():
                game = self._game()
                if game is None:  # unknown: keep the current state, look again
                    self._set_state(self.state, self.detail)
                    self._stop.wait(self.poll_idle_s)
                    continue
                if not game:
                    self._set_state("waiting_for_game")
                    self._stop.wait(self.poll_idle_s)
                    continue
                over = self._over_budget()
                if over is not None:
                    self._set_state("paused_budget", f"{over[0]:.1f} GB of recordings, limit {over[1]:.1f} GB")
                    self._stop.wait(self.poll_idle_s)
                    continue
                if self._show_age() is not None:
                    self._set_state("waiting_for_app", "an app launch is waiting for the lock")
                    self._stop.wait(self.poll_idle_s)
                    continue
                if not self.lock.acquire():
                    self._set_state("waiting_for_app")
                    self._stop.wait(self.poll_idle_s)
                    continue
                reason = self._hold()
                if reason == "app":
                    self._stop.wait(self.after_handover_s)  # the app is starting: it takes the lock now
                elif reason == "error":
                    self._stop.wait(ERROR_RETRY_S)
        except KeyboardInterrupt:  # a dev run in a terminal: Ctrl+C is a stop request
            self._stop.set()
        finally:
            self.lock.release()
            self.holds_lock = False
            with contextlib.suppress(OSError):
                (self.user_dir / RECORDER_STOP).unlink()
            self._set_state("stopped", force=True)
            log.info("background recorder stopped")
        return 0

    def _game(self) -> bool | None:
        """``is_game_running()``, or None when it fails (logged once per streak): unknown is not "gone"."""
        try:
            running = bool(self.is_game_running())
        except Exception:
            if not self._game_failing:
                log.warning("could not tell whether the game runs - keeping the current state", exc_info=True)
            self._game_failing = True
            return None
        if self._game_failing:
            log.info("the game check works again")
        self._game_failing = False
        return running

    def _over_budget(self) -> tuple[float, float] | None:
        """(folder GB, limit GB) when the recordings folder is over the player's footage budget + 10 GB.
        Measured at most every ``budget_check_s`` (one walk of the session folders); never deletes."""
        if self.budget_gb is None:
            return None
        now = time.monotonic()
        if now < self._budget_next:
            return self._over
        self._budget_next = now + self.budget_check_s
        try:
            limit = self.budget_gb()
        except Exception:
            log.warning("could not read the footage budget", exc_info=True)
            limit = None
        if limit is None:
            self._over = None
            return None
        size = recordings_bytes(self.user_dir / "recordings") / 1e9
        over = (size, float(limit)) if size > limit else None
        if (over is None) != (self._over is None):
            if over:
                log.warning("pausing: %.1f GB of recordings, more than the budget + 10 GB (%.1f GB)", *over)
            else:
                log.info("the recordings folder is back under its limit (%.1f GB): recording again", size)
        self._over = over
        return over

    def _may_record(self) -> bool:
        """The host's ``record_gate``: no session opens once the hand-over has begun."""
        return not self._closing

    def _hold(self) -> str:
        """Record while holding the lock. Returns why it ended: "app" (a launch asked for the lock), "game"
        (the game closed), "stop" (stop requested) or "error" (the live pipeline failed to start)."""
        self._closing, self._reason, self._host = False, "", None
        self._done.clear()
        self.holds_lock = True
        self._info = {}
        self._set_state("starting", "taking the live lock", force=True)
        watcher = threading.Thread(target=self._watch, name="recorder.watch", daemon=True)
        watcher.start()
        host: Host | None = None
        started = False  # start() was CALLED: a host that raised half-way has sensors running too
        try:
            try:
                host = self.host_factory(self._may_record)
                with self._gate_lock:
                    if self._closing:  # a launch asked while the pipeline was being built: never start it
                        return self._reason
                    self._host = host
                started = True
                host.start()
            except Exception:
                log.exception("the live pipeline failed to start")
                self._begin_close("error")
                self._set_state("error", force=True)
                return "error"
            self.sessions_started += 1
            next_game = time.monotonic() + self.game_check_s
            picture = (-1, "", time.monotonic())  # (frames, session, when the frame count last grew)
            while not self._done.wait(min(1.0, self.status_every_s)):
                with contextlib.suppress(Exception):
                    self._info = host.info()
                info = self._info
                frames, session, now = int(info.get("frames", 0)), str(info.get("session", "")), time.monotonic()
                if frames > picture[0] or session != picture[1]:
                    picture = (frames, session, now)
                detail = "a trial is running" if info.get("in_trial") else ""
                if (
                    session
                    and info.get("foreground")
                    and not info.get("paused")
                    and now - picture[2] > self.no_picture_s
                ):
                    detail = f"recording, but no picture for {now - picture[2]:.0f} s while the game is in front"
                self._set_state("recording", detail, unless_closing=True)
                if time.monotonic() >= next_game:
                    next_game = time.monotonic() + self.game_check_s
                    if self._game() is False:
                        self._begin_close("game")
                    elif self._over_budget() is not None:
                        self._begin_close("budget")
            return self._reason
        except BaseException:
            self._begin_close("stop")
            raise
        finally:
            self._begin_close(self._reason or "stop")  # no-op when already closed
            self._done.set()
            watcher.join(timeout=5.0)
            if host is not None and started:
                try:
                    host.stop()  # the sensors: after the lock is gone, the app's start-up overlaps this
                except Exception:
                    log.exception("stopping the live pipeline failed")
            self._host = None

    def _watch(self) -> None:
        """While the lock is held: a launch's ``show.request`` or a stop request ends the hold at once."""
        while not self._done.is_set():
            if self.stop_requested():
                self._begin_close("stop")
                return
            if self._show_age() is not None:
                self._begin_close("app")
                return
            self._done.wait(self.poll_hold_s)

    def _begin_close(self, reason: str) -> None:
        """Close the session, then let go of the lock (in that order: nothing of ours is open for writing
        when the app starts). Runs once per hold, from whichever thread sees the reason first. The
        ``show.request`` stays where it is: the waiting launch takes the lock and removes it."""
        with self._gate_lock:
            if self._closing:
                return
            self._closing, self._reason = True, reason
            host = self._host
        t0 = time.perf_counter()
        info = dict(self._info)
        with contextlib.suppress(Exception):
            if host is not None:
                info = host.info()
        self._set_state("handing_over" if reason == "app" else "stopping", reason, force=True)
        if host is not None:
            try:
                host.end_recording()
            except Exception:
                log.exception("closing the recording failed")
        self.lock.release()
        self.holds_lock = False
        ms = round((time.perf_counter() - t0) * 1000.0)
        if reason == "app":
            self.handovers += 1
            in_trial = bool(info.get("in_trial"))
            self.last_handover = {
                "unix": round(time.time(), 1),
                "ms": ms,
                "in_trial": in_trial,
                "session": info.get("session", ""),
            }
            log.info(
                "handed the live lock to the app %d ms after its request%s",
                ms,
                (
                    f": the trial in progress is split - session {info.get('session', '?')} ends here, the app records "
                    "the rest only if its Learn mode is on, and the seconds of its start-up are not recorded"
                    if in_trial
                    else ""
                ),
            )
        else:
            log.info("recording closed (%s) in %d ms", reason, ms)
        self._info = {}
        self._done.set()
        self._set_state("waiting_for_app" if reason == "app" else "stopping", force=True)


# --------------------------------------------------------------------------- entry points
def _ago(unix: float | None) -> str:
    if not unix:
        return "?"
    return time.strftime("%H:%M:%S", time.localtime(float(unix)))


def status_text(user_dir: Path, *, running: bool | None = None, now: float | None = None) -> tuple[str, bool]:
    """What ``--recorder --status`` prints, and whether a recorder runs (its guard mutex exists)."""
    if running is None:
        running = mutex_exists(mutex_name(user_dir, "recorder"))
    now = time.time() if now is None else now
    doc = read_recorder_status(user_dir) or {}
    lines = []
    if running:
        lines.append(
            f"DeadByMapper background recorder: RUNNING (pid {doc.get('pid', '?')}, version {doc.get('version', '?')})"
        )
        state = doc.get("state_text") or STATE_TEXT.get(doc.get("state", ""), "?")
        lines.append(f"  state:     {state} (since {_ago(doc.get('since_unix'))})")
        if doc.get("holds_lock") and doc.get("session"):
            trial = ", a trial is running" if doc.get("in_trial") else ""
            paused = f", PAUSED ({doc['paused']})" if doc.get("paused") else ""
            lines.append(
                f"  session:   {doc['session']}, {float(doc.get('recorded_min', 0.0)):.1f} min recorded{trial}{paused}"
            )
            lines.append(
                f"  recorded:  {int(doc.get('frames', 0))} frames, {int(doc.get('key_events', 0))} key events, "
                f"{float(doc.get('sound_s', 0.0)):.0f} s of sound"
            )
        else:
            lines.append("  session:   none open")
    else:
        last = f" (last state: {doc.get('state', '?')} at {_ago(doc.get('updated_unix'))})" if doc else ""
        lines.append(f"DeadByMapper background recorder: not running{last}")
    try:
        free = shutil.disk_usage(user_dir).free / 1e9
        lines.append(f"  free disk: {free:.1f} GB (recording pauses under 5 GB)")
    except OSError:
        lines.append("  free disk: unknown")
    started, handed = doc.get("sessions_started", 0), doc.get("handovers", 0)
    lines.append(f"  sessions started this run: {started}, hand-overs to the app: {handed}")
    ho = doc.get("last_handover")
    if isinstance(ho, dict):
        trial = " during a trial (split)" if ho.get("in_trial") else ""
        lines.append(f"  last hand-over: {_ago(ho.get('unix'))}, {ho.get('ms', '?')} ms{trial}")
    if running and doc.get("updated_unix"):
        lines.append(f"  status written {max(0.0, now - float(doc['updated_unix'])):.0f} s ago")
    lines.append(f"  user folder: {user_dir}")
    return "\n".join(lines), running


def _budget_gb() -> float:
    """The player's footage budget (``learn.keep_media_gb``, read fresh) + ``BUDGET_SLACK_GB``."""
    return float(read_settings_readonly().learn.keep_media_gb) + BUDGET_SLACK_GB


def recorder_main(*, status: bool = False) -> int:
    from .config.paths import user_dir

    ud = user_dir()
    if status:
        text, running = status_text(ud)
        if sys.stdout is not None:
            print(text, flush=True)
        return 0 if running else 1
    dry = bool(os.environ.get(DRY_ENV))
    if dry and not os.environ.get("DBM_USER_DIR"):
        log.error("%s is for tests only and needs a throw-away DBM_USER_DIR - not starting", DRY_ENV)
        return 2
    guard = InstanceLock(ud, kind="recorder", fail_open=False)
    if not acquire_retrying(guard, timeout_s=1.5):  # a --status probe may hold it for an instant
        log.warning("a background recorder already runs for %s - not starting a second one", ud)
        if sys.stderr is not None:
            print("A DeadByMapper background recorder is already running for this user folder.", file=sys.stderr)
        return 3
    try:
        if dry:
            dry_game = ud / DRY_GAME_FILE
            runner = BackgroundRecorder(ud, host_factory=DryHost, is_game_running=dry_game.exists, budget_gb=_budget_gb)
        else:
            from .gamelink.win32_util import set_dpi_awareness

            set_dpi_awareness()
            from .capture.regions import CalibrationStore

            CalibrationStore.process_readonly = True  # the per-PC HUD calibration belongs to the app
            runner = BackgroundRecorder(ud, host_factory=AppHost, budget_gb=_budget_gb)
        return runner.run()
    finally:
        guard.release()
