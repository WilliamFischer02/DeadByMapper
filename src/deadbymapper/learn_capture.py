"""Learn capture and session handling (docs/LEARNING.md), out of app.py (m14/app-split).

The composition root (``app.App``) builds and wires this; everything here was App's own code before and
behaves the same (``tests/test_learn_capture_pin.py``).

Masks for stored video: the in-trial column of other players' names is blacked out in every stored frame.
"""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING

from .core.bus import EventBus
from .core.events import Event, InputFocusChanged, KeyEvent, MatchState, MatchStateChanged, ScreenObserved, Tick
from .input.keymap import Action
from .learning.view import LearnView
from .recording.media import MediaRecorder
from .recording.recorder import SessionRecorder

if TYPE_CHECKING:
    from .app import App

log = logging.getLogger(__name__)

STORED_VIDEO_MASK = ("survivor_names",)  # hud regions blacked out in stored learn video (other players' names)
# The same column as measured at 1920x1080 / HUD 100 %, a little padded: used when the regions file
# cannot be read, so stored video is never left unmasked.
DEFAULT_NAME_MASK = ((0.090, 0.370, 0.135, 0.340),)

Rects = tuple[tuple[float, float, float, float], ...]


# ---------------------------------------------------------------------- name masks (pure; any thread)
def mask_hud_scale() -> float | None:
    """The HUD scale the name mask is placed with: the game's setting, or None when it is unknown
    (unreadable, absent, out of range - a value of 0 in the file gave a mask of zero area, review 8b).
    Unknown means the WIDEST mask: the name column under every possible HUD scale."""
    try:
        from .gamelink.game_config import hud_scale, read_perception_settings

        hud = hud_scale(read_perception_settings())
    except Exception:
        log.warning("HUD scale unreadable - masking names at every HUD scale", exc_info=True)
        return None
    return hud


def mask_scales(hud: float | None) -> tuple[float, ...]:
    from .gamelink.game_config import HUD_SCALES_POSSIBLE

    return HUD_SCALES_POSSIBLE if hud is None else (hud,)


def bounding(rect_sets: list[Rects]) -> tuple:
    """Per position, the bounding box of the rectangles at that position in every set (one set: as is)."""
    if len(rect_sets) == 1:
        return tuple(rect_sets[0])
    out = []
    for rects in zip(*rect_sets, strict=True):
        x0, y0 = min(r[0] for r in rects), min(r[1] for r in rects)
        x1, y1 = max(r[0] + r[2] for r in rects), max(r[1] + r[3] for r in rects)
        out.append((x0, y0, x1 - x0, y1 - y0))
    return tuple(out)


def stored_video_mask() -> Rects:
    """Rectangles blacked out in stored learn video: the in-trial column of other players' names.
    No detector reads it (it is a ``never_ocr`` region), so nothing is lost by not keeping it.
    Never fails open: if the regions cannot be read, the measured default rectangle (HUD scale
    100 %) is used - video is not stored unmasked; an unknown HUD scale masks every scale's place."""
    hud = mask_hud_scale()
    try:
        from .capture.regions import load_regions

        regions = load_regions()
        sets = []
        for s in mask_scales(hud):
            rects = []
            for name in STORED_VIDEO_MASK:
                r = regions[name].scaled(s)
                if not (r.w > 0.01 and r.h > 0.01):
                    raise ValueError(f"{name}: empty mask at HUD scale {s}")
                rects.append((r.x, r.y, r.w, r.h))
            sets.append(tuple(rects))
        return bounding(sets)
    except Exception:
        log.exception("name regions unreadable - masking the default name column")
        return DEFAULT_NAME_MASK


def stored_video_mask_for() -> Callable[[int, int], Rects]:
    """The name mask per stored frame size. At 16:9 it is exactly ``stored_video_mask()``; at another
    aspect ratio, where the game's HUD layout is not known for certain, it is the union of the name
    column under EVERY candidate layout, padded - too much black is harmless, a name is not."""
    fallback = stored_video_mask()
    hud = mask_hud_scale()

    def rects(w: int, h: int) -> Rects:
        if h <= 0 or abs(w / h - 16 / 9) <= 0.01 * (16 / 9):
            return fallback
        from .capture.regions import privacy_mask_rects

        pad = 0.01
        out = []
        sets = [privacy_mask_rects(STORED_VIDEO_MASK, w, h, s) for s in mask_scales(hud)]
        for x, y, rw, rh in bounding(sets):
            x0, y0 = max(0.0, x - pad), max(0.0, y - pad)
            out.append((x0, y0, min(1.0, x + rw + pad) - x0, min(1.0, y + rh + pad) - y0))
        return tuple(out)

    return rects


# ---------------------------------------------------------------------- the learn capture of a live run
DETECTION_ALIVE_NS = 15_000_000_000  # a screen observation this recent = automatic detection is working
IDLE_AFTER_NS = 20_000_000_000  # menus are recorded at full rate this long before thinning out
# No new frame from the capture for this long, no trial and nobody walking: there is no game to record. The EVENT
# trail thins out then too (the app left open with the game closed wrote 32 clock ticks a second: 6 MB an hour,
# measured 2026-12-18). The picture and the sound keep their own rule - there is none to store anyway.
NO_PICTURE_NS = 15_000_000_000
MOVE_HOLD_NS = 1_000_000_000  # a movement key held this long is walking, not typing in a menu
MOVE_STALE_NS = 120_000_000_000  # a hold with no report for this long: its release was not seen
MOVING_RECENT_NS = 30_000_000_000  # walked this recently = a trial is being played, whatever the screen says


class LearnCapture:
    """Learn mode's recording of a live run: one session (events + picture + sound) per trial, opened and
    closed with the trial and with the learn switch, menus thinned to an idle trail, each closed session
    handed to the digest. Built and wired by ``App``; it reads the App's sensors, recorder slot, state
    machine and game context through ``app`` (the code was App's own before m14/app-split).

    Threads (unchanged from App): ``attach`` and ``session_meta`` at construction (main thread);
    ``start`` / ``stop`` from App.start / App.stop (main thread), ``set_enabled`` (the dashboard's worker),
    ``end_recording`` (the background recorder's thread) and the ``learn.rotate`` thread - all under
    ``lock``; ``view`` from the UI's snapshot (Qt thread) and the background recorder; the ``on_*``
    handlers and ``on_hud_scale_changed`` on the bus dispatcher thread (keep them tiny)."""

    def __init__(self, app: App, *, enabled: bool) -> None:
        self.app = app
        # Learn mode (docs/LEARNING.md): live sessions are recorded WITH picture and sound so the
        # digest can turn them into knowledge. Capture only happens with real sensors (live mode);
        # the flag itself can be flipped in any mode (``set_enabled``).
        self.enabled = enabled
        self.media: MediaRecorder | None = None
        self.lock = threading.RLock()
        self.owns_recorder = False
        self.session_had_trial = False
        self.state = MatchState.OFFLINE
        self.state_ns = 0
        self.screen_seen_ns: int | None = None
        self.idle_checked_ns = 0
        self.picture_seq: int | None = None  # the capture's newest frame at the last check ...
        self.picture_ns = 0  # ... and when it last was a new one
        self.no_picture = False
        self.move_vks = frozenset(
            vk
            for a in (Action.MOVE_FORWARD, Action.MOVE_BACK, Action.MOVE_LEFT, Action.MOVE_RIGHT)
            for vk in app.keymap.bindings.get(a, ())
        )
        self.move_held: dict[int, tuple[int, int]] = {}  # vk -> (held since, last report)
        self.moving_ns: int | None = None

    def attach(self, bus: EventBus) -> None:
        bus.subscribe(MatchStateChanged, self.on_state)
        bus.subscribe(ScreenObserved, self.on_screen)
        bus.subscribe(KeyEvent, self.on_key)
        bus.subscribe(InputFocusChanged, self.on_focus)
        bus.subscribe(Tick, self.on_tick)

    def session_meta(self, *, learn: bool = False) -> dict[str, object]:
        """Context a later digest needs to interpret a recording (no personal data)."""
        app = self.app
        meta: dict[str, object] = {"mode": app.mode, "learn": learn}
        if app.recorder_mode:
            meta["recorder"] = True  # made by the background recorder (same formats, digested by the app)
        if app.mode == "live":
            try:
                from .gamelink.game_config import read_perception_settings

                meta["game_settings"] = read_perception_settings()
            except Exception:
                log.debug("could not read the game's settings for the session meta", exc_info=True)
            from .input.os_pointer import read_pointer_settings

            pointer = read_pointer_settings()  # evidence only (input/os_pointer.py): used by nothing
            if pointer:
                meta["os_pointer"] = pointer
        if learn:
            meta["media"] = {
                "video_fps": app.settings.learn.video_fps,
                "video_width": app.settings.learn.video_width,
                "audio": "mono pcm16 at the source rate",
                "audio_source": "process",  # game-only by construction: other sources are refused
            }
        return meta

    # ------------------------------------------------------------------ switch
    def set_enabled(self, enabled: bool) -> None:
        """Switch learn mode on or off (dashboard toggle). Persisted; takes effect immediately."""
        from .config.settings import save_settings

        app = self.app
        with self.lock:
            if enabled == self.enabled:
                return
            self.enabled = enabled
            app.settings.learn.enabled = enabled
            try:
                if not app.recorder_mode:  # the recorder never writes the player's settings
                    save_settings(app.settings)
            except OSError:
                log.exception("could not persist the learn-mode setting")
            if enabled:
                self.start()
            else:
                self.stop()

    # ------------------------------------------------------------------ sessions
    def start(self) -> None:
        """Open a session (events + picture + sound). Live mode only: there is nothing real to learn
        from the simulator or from a replay."""
        app = self.app
        with self.lock:
            if app.mode != "live" or self.media is not None or app.capture is None:
                return
            gate = app.record_gate
            if gate is not None and not gate():
                return
            opened_here = app.recorder is None
            if app.recorder is None:
                # Protected from the digest BEFORE the folder exists, not once its video runs: in between, the
                # folder is a finished-looking session with no events. On Windows the open events file covers that
                # gap (``digest.being_written``); the order must not depend on it (Linux CI: the worker digested
                # each new session at once, empty, and it then counted as learned). The name is the recorder's own.
                stamp = time.strftime("%Y-%m-%d_%H%M%S")
                app.digest.active_session = stamp
                try:
                    app.recorder = SessionRecorder(name=stamp, notes="mode=live", meta=self.session_meta(learn=True))
                except BaseException:
                    app.digest.active_session = None
                    raise
                self.write_session_context(app.recorder)
                app.recorder.attach(app.bus)
                self.owns_recorder = True
            else:
                app.recorder.update_meta(self.session_meta(learn=True))
            try:
                self._start_media(app.recorder)
            except BaseException:
                # Nothing half-open stays behind (review 14): the session this call opened is detached and
                # closed, so a failed start neither keeps writing events nor holds events.jsonl open.
                if opened_here and app.recorder is not None:
                    try:
                        app.recorder.close()
                    except Exception:
                        log.exception("could not close the session after a failed start")
                    app.recorder = None
                    self.owns_recorder = False
                    app.digest.active_session = None
                raise

    def _start_media(self, recorder: SessionRecorder) -> None:
        """The picture and sound half of ``start`` (the learn lock is held). A recorder that fails to start
        takes back its audio tap and whatever it had opened before it raises."""
        app = self.app
        media = MediaRecorder(
            app.bus,
            app.clock,
            recorder.dir,
            app.capture.mailbox,  # type: ignore[union-attr]
            fps=app.settings.learn.video_fps,
            max_width=app.settings.learn.video_width,
            # a session the player asked for with --record keeps its whole menu trail
            idle_keep_segments=5 if self.owns_recorder else None,
            # Only the game's own sound is ever stored: if Windows falls back to device loopback
            # (every app's audio), the recorder refuses the blocks (docs/FAIR_PLAY.md).
            audio_allowed=lambda audio=app.audio: bool(getattr(audio, "game_only", False)),
            mask=stored_video_mask(),
            mask_for=stored_video_mask_for(),
        )
        pipeline = getattr(app.audio, "pipeline", None)
        if pipeline is not None:
            # copy-on-write: the audio analysis thread iterates this list
            pipeline.raw_taps = [*pipeline.raw_taps, media.audio_tap]
        try:
            media.start()
        except BaseException:
            if pipeline is not None:
                pipeline.raw_taps = [t for t in pipeline.raw_taps if t != media.audio_tap]
            try:
                media.stop()  # threads or index files it opened before it failed
            except Exception:
                log.exception("could not stop a learn recorder that failed to start")
            raise
        self.media = media
        if self.owns_recorder:
            # Menus: a thin trail of ticks and per-frame observations instead of 60+ lines a second.
            # A session the player asked for with --record keeps every event (exact replay).
            recorder.idle = lambda m=media, c=self: m.idle or c.no_picture
        self.session_had_trial = False
        app.digest.active_session = recorder.dir.name

    def write_session_context(self, recorder: SessionRecorder) -> None:
        """A session that starts while the app is already running (learn mode switched on later, or the
        next session after a trial) must still be replayable and learnable on its own: what was true
        when it began - the game process and its window, the match state, the map of a trial in
        progress - becomes its first events. Without the process / window events an in-app replay of
        the session never leaves OFFLINE (seen on 2026-11-10_165507). The state and map events are for
        the learners and `tools/replay_localizer.py`; the in-app replay re-derives both from the
        picture and skips the recorded ones."""
        import dataclasses

        app = self.app
        now = app.clock.now_ns()
        with app._lock:
            proc, win = app._proc, app._win
        # read once each: the bus thread may replace or clear them while this runs
        gs_evt = app._gs_evt  # the game's settings (sensitivity, FOV, frame cap, smoothing flags)
        map_evt = app._map_evt
        context: list[Event] = [dataclasses.replace(e, ts_ns=now) for e in (proc, win, gs_evt) if e is not None]
        sm = app.state_machine
        if sm.state != MatchState.OFFLINE:
            context.append(MatchStateChanged(ts_ns=now, state=sm.state, role=sm.role, manual=sm.manual))
            in_trial = sm.state in (MatchState.LOADING, MatchState.IN_MATCH)
            if in_trial and map_evt is not None:
                context.append(dataclasses.replace(map_evt, ts_ns=now))
        for e in context:
            recorder.write(e)

    def stop(self) -> None:
        app = self.app
        with self.lock:
            media, self.media = self.media, None
            if media is None:
                return
            pipeline = getattr(app.audio, "pipeline", None)
            if pipeline is not None:
                pipeline.raw_taps = [t for t in pipeline.raw_taps if t != media.audio_tap]
            media.stop()
            if self.owns_recorder and app.recorder is not None:
                app.recorder.close()
                app.recorder = None
                self.owns_recorder = False
            app.digest.active_session = None
            app.digest.request()

    def end_recording(self) -> None:
        """Close the open learn session now (video segment, WAV, index, events), sensors still running.
        The background recorder calls it from its own thread before it hands the lock to the app; with
        ``record_gate`` saying no first, no new session opens after it."""
        self.stop()

    def _rotate(self) -> None:
        with self.lock:
            if self.media is None or not self.owns_recorder:
                return
            self.stop()
            if self.enabled:
                self.start()

    def on_hud_scale_changed(self) -> None:  # bus thread
        media = self.media  # (no lock: a recorder made after this reads the changed setting itself)
        if media is not None:  # the names move with the HUD: mask their new place as well (review 10c)
            media.add_mask(stored_video_mask(), stored_video_mask_for())

    # ------------------------------------------------------------------ bus handlers (dispatcher thread)
    def on_screen(self, e: ScreenObserved) -> None:  # bus thread: keep it tiny
        self.screen_seen_ns = e.ts_ns

    def on_key(self, e: KeyEvent) -> None:  # bus thread: keep it tiny
        """A movement key held for a second is the player walking: proof of a trial that needs no
        detector (menus are driven with the mouse, and typing never holds a key that long). It keeps the
        recorder at full rate even if the screen classifier is wrong about where we are. Only keys the
        privacy gate already lets through arrive here (input/privacy.py)."""
        if e.vk not in self.move_vks:
            return
        held = self.move_held.get(e.vk)
        if held is not None and e.ts_ns - held[0] >= MOVE_HOLD_NS:
            self._walked(e.ts_ns)
        if e.down:
            self.move_held[e.vk] = (held[0] if held is not None else e.ts_ns, e.ts_ns)
        else:
            self.move_held.pop(e.vk, None)

    def on_focus(self, e: InputFocusChanged) -> None:  # bus thread: keep it tiny
        if not e.camera_control:
            self.move_held.clear()  # the game lost focus: the releases will never be seen

    def _walked(self, ts_ns: int) -> None:
        self.moving_ns = ts_ns
        self.no_picture = False
        media = self.media
        if media is not None:
            media.idle = False  # at once, not at the next check

    def on_tick(self, e: Tick) -> None:  # bus thread: keep it tiny
        """Menus and lobbies are recorded as a thin 1 fps trail without sound (of which the recorder keeps
        only the last few minutes) - but only while automatic detection is demonstrably alive and the
        player is not walking, so a broken detector can never cost us a trial's footage."""
        if e.ts_ns - self.idle_checked_ns < 1_000_000_000:
            return
        self.idle_checked_ns = e.ts_ns
        media = self.media
        if media is None:
            return
        detecting = self.screen_seen_ns is not None and e.ts_ns - self.screen_seen_ns < DETECTION_ALIVE_NS
        in_trial = self.state in (MatchState.LOADING, MatchState.IN_MATCH, MatchState.POST_MATCH)
        # Windows repeats only the key pressed last: W held under a sprint key sends nothing until it is
        # released, so a hold is also judged here, once a second.
        for vk, (since, last) in list(self.move_held.items()):
            if e.ts_ns - last > MOVE_STALE_NS:
                del self.move_held[vk]
            elif e.ts_ns - since >= MOVE_HOLD_NS:
                self.moving_ns = e.ts_ns
        moving = self.moving_ns is not None and e.ts_ns - self.moving_ns < MOVING_RECENT_NS
        media.idle = detecting and not in_trial and not moving and e.ts_ns - self.state_ns > IDLE_AFTER_NS
        # A broken detector still gets frames; a game that is not running sends none.
        frame = media.mailbox.peek() if media.mailbox is not None else None
        seq = frame.seq if frame is not None else 0
        if seq != self.picture_seq:
            self.picture_seq, self.picture_ns = seq, e.ts_ns
        self.no_picture = not in_trial and not moving and e.ts_ns - self.picture_ns > NO_PICTURE_NS

    def on_state(self, e: MatchStateChanged) -> None:  # bus thread: keep it tiny
        """One learn session per trial: when the player is back in the menus after a trial, close the
        session (the digest worker picks it up right away) and open a fresh one. (App's own handler for
        this event, subscribed just before this one, clears the trial's map and applies the turn rate.)"""
        self.state, self.state_ns = e.state, e.ts_ns
        if e.state in (MatchState.LOADING, MatchState.IN_MATCH):
            self.no_picture = False
        if e.state in (MatchState.LOADING, MatchState.IN_MATCH) and self.media is not None:
            self.media.idle = False  # full rate from the first frame of the load-in
        if e.state == MatchState.IN_MATCH:
            self.session_had_trial = True
        elif (
            e.state in (MatchState.MENU, MatchState.LOBBY, MatchState.OFFLINE)
            and self.session_had_trial
            and self.media is not None
        ):
            self.session_had_trial = False
            threading.Thread(target=self._rotate, name="learn.rotate", daemon=True).start()

    # ------------------------------------------------------------------ the dashboard's card
    def view(self) -> LearnView:
        app = self.app
        d = app.digest.view()
        media = self.media
        stats = media.stats() if media is not None else None
        if media is not None:
            media.poll_disk()  # the pause must end on the card when space is freed, frames or not
        low = media is not None and media.disk_low
        return LearnView(
            enabled=self.enabled,
            recording=stats is not None and stats.frames > 0 and not low,
            paused="disk" if low else "",
            free_gb=round(media.free_gb, 1) if low and media is not None else 0.0,
            need_gb=media.min_free_gb if low and media is not None else 0.0,
            session=app.digest.active_session or "",
            recorded_min=round(stats.frames / max(app.settings.learn.video_fps, 1e-6) / 60.0, 1) if stats else 0.0,
            media_gb=d.media_gb,
            extracted_gb=d.extracted_gb,
            sessions_digested=d.sessions_digested,
            sessions_pending=d.sessions_pending,
            auto=app.digest.auto,
            trials_learned=d.trials_learned,
            digest_state=d.state,
            digest_detail=d.detail,
            topics=d.topics,
            last_gain=d.last_gain,
            maps=d.maps,
        )
