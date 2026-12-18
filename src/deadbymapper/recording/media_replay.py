"""Replay the picture and sound of a learn session in real time, as if the sensors were live.

``python -m deadbymapper --replay <session>`` then runs the WHOLE live pipeline (perception on the
recorded frames, audio analysis on the recorded game audio, the localizer on the recorded inputs)
without the game - so a detector can be checked end to end against a real trial, and the UI can be
screenshotted in the states a real trial produces.

    ReplayTimebase       recorded ts_ns -> live clock (shared by events, frames and audio)
    ReplayFrameSource    Service with a ``mailbox`` like a capture source; puts recorded frames on time
    ReplayAudioSource    an ``audio.sources.AudioSource``: pushes recorded blocks to the sink on time
"""

from __future__ import annotations

import logging
import threading
import wave
from pathlib import Path

import numpy as np

from ..audio.sources import BlockSink, SourceInfo
from ..capture.base import FrameMailbox
from ..capture.frame import Frame
from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.lifecycle import Service
from .media import read_audio_index, read_frames_index

log = logging.getLogger(__name__)


class ReplayTimebase:
    """Maps the recording's clock onto the live clock: ``start_rec_ns`` plays at ``begin()`` time."""

    def __init__(self, clock: Clock, start_rec_ns: int, speed: float = 1.0) -> None:
        self.clock = clock
        self.start_rec_ns = int(start_rec_ns)
        self.speed = max(float(speed), 1e-3)
        self._t0_live = clock.now_ns()

    def begin(self) -> None:
        self._t0_live = self.clock.now_ns()

    def live(self, rec_ns: int) -> int:
        return self._t0_live + int((rec_ns - self.start_rec_ns) / self.speed)

    def wait_until(self, rec_ns: int, stop: threading.Event) -> bool:
        """Sleep until the recorded moment is due. False if stopped while waiting."""
        while True:
            delay_s = (self.live(rec_ns) - self.clock.now_ns()) / 1e9
            if delay_s <= 0:
                return not stop.is_set()
            if stop.wait(min(delay_s, 0.25)):
                return False


def first_media_ns(session_dir: Path) -> int | None:
    """Recorded time of the first video frame (or first audio block) - the '0 s' of contact sheets."""
    frames = read_frames_index(session_dir)
    if frames:
        return frames[0][2]
    audio = read_audio_index(session_dir)
    return audio[0][3] if audio else None


class ReplayFrameSource(Service):
    name = "capture.replay"

    def __init__(
        self, bus: EventBus, clock: Clock, session_dir: Path, timebase: ReplayTimebase, *, client_width: int = 0
    ) -> None:
        super().__init__(bus, clock)
        self.dir = session_dir
        self.timebase = timebase
        self.client_width = client_width  # true game client width (frames were downscaled when recorded)
        self._mailbox = FrameMailbox()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.frames_played = 0

    @property
    def mailbox(self) -> FrameMailbox:
        return self._mailbox

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        self.set_health("down", "stopped")

    def _run(self) -> None:
        import cv2

        index = [f for f in read_frames_index(self.dir) if f[2] >= self.timebase.start_rec_ns]
        if not index:
            self.set_health("down", "this session has no recorded picture")
            return
        self.set_health("ok", f"Replaying {len(index)} recorded frames")
        cap = None
        cap_seg = -1
        next_i = -1
        try:
            for seg, i, ts in index:
                if not self.timebase.wait_until(ts, self._stop):
                    return
                if seg != cap_seg:
                    if cap is not None:
                        cap.release()
                    cap = cv2.VideoCapture(str(self.dir / f"frames_{seg:03d}.mp4"))
                    cap_seg, next_i = seg, 0
                assert cap is not None
                if next_i != i:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, i)
                ok, img = cap.read()
                next_i = i + 1
                if not ok:
                    continue
                # Late by more than half a second (slow decode / machine busy): drop to stay real-time.
                if self.clock.now_ns() - self.timebase.live(ts) > 500_000_000:
                    continue
                scale = img.shape[1] / self.client_width if self.client_width > img.shape[1] else 1.0
                self._mailbox.put(Frame(self.timebase.live(ts), img, scale))
                self.frames_played += 1
            self.set_health("ok", "Replay finished")
        except Exception as exc:  # degrade, never crash
            log.exception("frame replay failed")
            self.set_health("down", f"replay error: {type(exc).__name__}: {exc}")
        finally:
            if cap is not None:
                cap.release()


def _recorded_game_audio(session_dir: Path) -> bool:
    try:
        from ..learning.session import SessionData

        return bool(SessionData(session_dir).audio_game_only)
    except Exception:
        log.warning("could not read whether %s recorded the game's own sound", session_dir, exc_info=True)
        return False


class ReplayAudioSource:
    """Feeds the recorded game audio to the heartbeat/cue pipeline at the recorded pace."""

    kind = "process"  # it IS game-only audio (recorded from process loopback)

    def __init__(self, session_dir: Path, timebase: ReplayTimebase) -> None:
        self.dir = session_dir
        self.timebase = timebase
        # the recording's own word that its sound is the game's (process loopback); the loopback service tags
        # the blocks game-only only then, and learned cues are published from game sound only (review of m20, S1)
        self.game_audio = _recorded_game_audio(session_dir)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._done = False

    def open(self, sink: BlockSink) -> SourceInfo:
        index = read_audio_index(self.dir)
        if not index:
            raise RuntimeError("this session has no recorded audio")
        with wave.open(str(self.dir / f"audio_{index[0][0]:03d}.wav"), "rb") as w:
            sr = w.getframerate()
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(sink, index), name="audio.replay", daemon=True)
        self._thread.start()
        return SourceInfo("process", f"recorded session {self.dir.name}", sr, 1, "int16")

    def alive(self) -> bool:
        return not self._done or (self._thread is not None and self._thread.is_alive())

    def close(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None

    def _run(self, sink: BlockSink, index: list[tuple[int, int, int, int]]) -> None:
        w: wave.Wave_read | None = None
        w_seg = -1
        pos = -1
        try:
            for seg, off, n, ts in index:
                if ts < self.timebase.start_rec_ns:
                    continue
                if not self.timebase.wait_until(ts, self._stop):
                    return
                if seg != w_seg:
                    if w is not None:
                        w.close()
                    w = wave.open(str(self.dir / f"audio_{seg:03d}.wav"), "rb")  # noqa: SIM115 - long-lived
                    w_seg, pos = seg, -1
                assert w is not None
                if pos != off:
                    w.setpos(min(off, w.getnframes()))
                pcm = np.frombuffer(w.readframes(n), dtype="<i2")
                pos = off + n
                if pcm.size:
                    sink(pcm.astype(np.float32) / 32768.0, 0)
        except Exception:
            log.exception("audio replay failed")
        finally:
            self._done = True
            if w is not None:
                w.close()
