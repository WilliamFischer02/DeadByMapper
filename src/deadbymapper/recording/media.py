"""Learn-mode media capture: the game picture and the game audio of a session, next to events.jsonl.

Session layout additions (docs/LEARNING.md):
    frames_000.mp4, frames_001.mp4 ...   downscaled capture, one file per ``segment_s`` (a crash or a
                                         killed process loses at most the open segment)
    frames.idx                           CSV ``segment,frame_index,ts_ns`` - one line per video frame
                                         that is still on disk (segment numbers may have gaps)
    audio_000.wav ...                    mono PCM16 at the source rate (a new file when the rate changes)
    audio.idx                            CSV ``segment,sample_offset,n_samples,ts_ns`` - one line per block;
                                         ``ts_ns`` is the arrival time of the block's LAST sample

Menus and lobbies cost almost nothing: while the app says ``idle`` the picture is a 1 fps trail without
sound, and of that trail only the newest ``idle_keep_segments`` whole segments are kept - older ones
are deleted as they roll out (a segment with even one full-rate frame is never touched). A game left
in the main menu overnight therefore leaves a few megabytes, not gigabytes.

Everything is observation of what the player already sees and hears (docs/FAIR_PLAY.md). The files stay
on this PC, are never uploaded, and the learning digest prunes them once their evidence is extracted.

Threads: ``learn.video`` pulls the latest frame from the capture mailbox at ``fps`` and encodes it;
``learn.audio`` drains a bounded queue fed by ``audio_tap`` (called on the audio analysis thread - it
only copies and enqueues). Any failure degrades this service; it never raises into the app.
"""

from __future__ import annotations

import contextlib
import logging
import shutil
import threading
import time
import wave
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Any

import numpy as np

from ..capture.base import FrameMailbox, downscale
from ..core.bus import EventBus
from ..core.clock import Clock, s_to_ns
from ..core.lifecycle import Service

log = logging.getLogger(__name__)

# (x, y, w, h) client fractions: where the survivor name column can be under any HUD layout at any aspect
# ratio. Blacked out in stored frames when the exact mask for a non-16:9 frame cannot be computed.
OFF_ASPECT_NAME_STRIP = (0.0, 0.30, 0.40, 0.55)

FRAMES_IDX = "frames.idx"
AUDIO_IDX = "audio.idx"


@dataclass(frozen=True, slots=True)
class MediaStats:
    frames: int
    video_segments: int
    audio_s: float
    audio_segments: int
    audio_dropped: int
    bytes_written: int


class MediaRecorder(Service):
    name = "learn.capture"

    def __init__(
        self,
        bus: EventBus,
        clock: Clock,
        session_dir: Path,
        mailbox: FrameMailbox | None,
        *,
        fps: float = 15.0,
        max_width: int = 1280,
        segment_s: float = 60.0,
        fourcc: str = "mp4v",
        audio_queue_blocks: int = 4000,
        idle_fps: float = 1.0,
        idle_keep_segments: int | None = 5,
        audio_allowed: Callable[[], bool] | None = None,
        mask: tuple[tuple[float, float, float, float], ...] = (),
        mask_for: Callable[[int, int], tuple[tuple[float, float, float, float], ...]] | None = None,
        min_free_gb: float = 5.0,
    ) -> None:
        super().__init__(bus, clock)
        self.dir = session_dir
        self.mailbox = mailbox
        # Normalised (x, y, w, h) rectangles blacked out in every stored frame (name plates).
        self.mask = tuple(mask)
        # The same, per stored frame size (the name column sits elsewhere at another aspect ratio).
        # Asked once per size; if it fails, ``mask`` is used - a frame is never stored unmasked.
        self.mask_for = mask_for
        self._mask_by_size: dict[tuple[int, int], tuple[tuple[float, float, float, float], ...]] = {}
        self.min_free_gb = float(min_free_gb)
        self.disk_low = False
        self.free_gb = 0.0  # what the drive had left at the last check (the dashboard quotes it when paused)
        self._disk_checked_t = 0.0  # time.monotonic() of the last check
        # Privacy gate for sound (docs/FAIR_PLAY.md): called per block; False = do not store it.
        self.audio_allowed = audio_allowed
        self.audio_refused = 0
        self._wav_unpatched = 0  # samples written since the WAV header was last brought up to date
        self.fps = float(fps)
        # Idle (menus, lobby): keep a thin 1 fps picture trail and no sound - enough to see what a
        # detector missed, a fraction of the storage. The app flips this from the match state.
        self.idle_fps = float(idle_fps)
        self.idle = False
        # ...and of that trail only the newest whole segments: the minutes before a trial loads are
        # what a missed load-in is diagnosed from; hours of main menu are worth nothing.
        # None = keep the whole trail (a session recorded on purpose).
        self.idle_keep_segments = None if idle_keep_segments is None else max(0, int(idle_keep_segments))
        self.idle_segments_dropped = 0
        self.max_width = int(max_width)
        self.segment_ns = s_to_ns(segment_s)
        self.fourcc = fourcc
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._lock = threading.Lock()
        # video state (learn.video thread only)
        self._writer: Any = None
        self._vsize: tuple[int, int] | None = None
        self._vseg = -1
        self._vseg_start_ns = 0
        self._vframe = 0
        self._vseg_active = False  # the open segment holds at least one full-rate (non-idle) frame
        self._idle_segs: deque[int] = deque()  # closed segments recorded entirely while idle, oldest first
        self._frames = 0
        self._vidx: IO[str] | None = None
        # audio state (queue shared; the rest learn.audio thread only)
        self._aq: deque[tuple[np.ndarray, int, int]] = deque()
        self._aq_max = int(audio_queue_blocks)
        self._acv = threading.Condition()
        self._adropped = 0
        self._wav: wave.Wave_write | None = None
        self._asr: int | None = None
        self._aseg = -1
        self._asample = 0
        self._asamples_total = 0
        self._asr_last = 0
        self._aidx: IO[str] | None = None
        self._last_detail_frames = -1

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self._stop.clear()
        self._vidx = (self.dir / FRAMES_IDX).open("a", encoding="ascii")
        self._aidx = (self.dir / AUDIO_IDX).open("a", encoding="ascii")
        self._threads = [threading.Thread(target=self._audio_loop, name="learn.audio", daemon=True)]
        if self.mailbox is not None:
            self._threads.append(threading.Thread(target=self._video_loop, name="learn.video", daemon=True))
        for t in self._threads:
            t.start()
        self.set_health("ok", "Learn mode: waiting for the game picture and sound")
        self._disk_low()  # known from the start: "ready" must not be said of a drive that is too full

    def stop(self) -> None:
        self._stop.set()
        with self._acv:
            self._acv.notify_all()
        for t in self._threads:
            t.join(timeout=5.0)
        self._threads = []
        self._close_video()
        self._close_audio()
        for f in (self._vidx, self._aidx):
            if f is not None:
                f.close()
        self._vidx = self._aidx = None
        self.set_health("down", "stopped")

    # ------------------------------------------------------------------ audio in (audio analysis thread)
    def audio_tap(self, mono: np.ndarray, sr: int, ts_ns: int) -> None:
        """Copy + enqueue only. Drop-oldest when the writer falls behind (counted).

        Sound is stored ONLY while ``audio_allowed()`` says the stream is the game's own. A device
        loopback fallback carries every app's audio (voice chat, music): none of it is ever written."""
        if self._stop.is_set() or mono.size == 0 or self.idle or self.disk_low:
            return
        if self.audio_allowed is not None and not self.audio_allowed():
            self.audio_refused += 1
            return
        with self._acv:
            if len(self._aq) >= self._aq_max:
                self._aq.popleft()
                self._adropped += 1
            self._aq.append((np.array(mono, dtype=np.float32, copy=True), int(sr), int(ts_ns)))
            self._acv.notify()

    # ------------------------------------------------------------------ threads
    def _video_loop(self) -> None:
        assert self.mailbox is not None
        seq = 0
        last_ts: int | None = None
        while not self._stop.is_set():
            try:
                frame = self.mailbox.wait_newer(seq, timeout=0.25)
                if frame is None:
                    continue
                seq = frame.seq
                fps = self.idle_fps if self.idle else self.fps
                min_gap_ns = int(0.9e9 / fps) if fps > 0 else 0
                if last_ts is not None and frame.ts_ns - last_ts < min_gap_ns:
                    continue
                last_ts = frame.ts_ns
                self._write_frame(frame.image, frame.ts_ns)
                self._report()
            except Exception as exc:  # degrade, never crash
                log.exception("learn video recording failed")
                self.set_health("degraded", f"video recording error: {type(exc).__name__}: {exc}")
                self._stop.wait(1.0)

    def _audio_loop(self) -> None:
        while True:
            with self._acv:
                if not self._aq:
                    if self._stop.is_set():
                        return
                    self._acv.wait(0.25)
                    continue
                mono, sr, ts_ns = self._aq.popleft()
            try:
                self._write_audio(mono, sr, ts_ns)
            except Exception as exc:  # degrade, never crash
                log.exception("learn audio recording failed")
                self.set_health("degraded", f"audio recording error: {type(exc).__name__}: {exc}")

    # ------------------------------------------------------------------ video
    def add_mask(
        self,
        mask: tuple[tuple[float, float, float, float], ...],
        mask_for: Callable[[int, int], tuple[tuple[float, float, float, float], ...]] | None = None,
    ) -> None:
        """Black out these rectangles TOO from the next frame on (the HUD scale changed during the session:
        which frame is the first one with the new HUD is not known, so the old place stays black)."""
        before, now = self.mask_for, mask_for
        self.mask = (*self.mask, *mask)
        if before is not None and now is not None:
            self.mask_for = lambda w, h: (*before(w, h), *now(w, h))
        self._mask_by_size = {}  # last: whoever sees the empty cache sees the new mask_for

    def _mask(self, w: int, h: int) -> tuple[tuple[float, float, float, float], ...]:
        by_size = self._mask_by_size  # first: a result made with the old mask never lands in a new cache
        if self.mask_for is None:
            return self.mask
        got = by_size.get((w, h))
        if got is None:
            # what is used when the lookup fails: the fixed rectangles, and - at any other shape than
            # 16:9, where they may miss the column (21:9: names up to x 0.28) - a wide strip as well
            safe = (
                self.mask if h <= 0 or abs(w / h - 16 / 9) <= 0.01 * (16 / 9) else (*self.mask, OFF_ASPECT_NAME_STRIP)
            )
            try:
                got = tuple(r for r in self.mask_for(w, h) if r[2] > 0 and r[3] > 0) or safe
            except Exception:
                log.exception("name mask for %dx%d failed - using the default rectangles", w, h)
                got = safe
            by_size[(w, h)] = got
        return got

    def _write_frame(self, image: np.ndarray, ts_ns: int) -> None:
        import cv2

        if image.shape[1] > self.max_width:
            image, _ = downscale(image, self.max_width)
        h, w = image.shape[:2]
        w2, h2 = w - (w % 2), h - (h % 2)  # MPEG-4 needs even dimensions
        if (w2, h2) != (w, h):
            image = np.ascontiguousarray(image[:h2, :w2])
        size = (w2, h2)
        mask = self._mask(w2, h2)
        if mask:
            # Other players' names are never needed by any learner: black them out before the frame is
            # stored. Copy first - the same array is being read by live perception.
            image = image.copy()
            for mx, my, mw, mh in mask:
                image[int(my * h2) : int((my + mh) * h2), int(mx * w2) : int((mx + mw) * w2)] = 0
        if self._writer is None or size != self._vsize or ts_ns - self._vseg_start_ns >= self.segment_ns:
            self._close_video()
            if self._disk_low():
                return  # checked once per segment; recording resumes when space is back
            self._vseg += 1
            path = self.dir / f"frames_{self._vseg:03d}.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*self.fourcc), self.fps, size)
            if not writer.isOpened():
                writer.release()
                raise RuntimeError(f"could not open a {self.fourcc} video writer for {path.name}")
            self._writer, self._vsize, self._vseg_start_ns, self._vframe = writer, size, ts_ns, 0
            self._vseg_active = False
        if not self.idle:
            self._vseg_active = True
        self._writer.write(image)
        assert self._vidx is not None
        self._vidx.write(f"{self._vseg},{self._vframe},{ts_ns}\n")
        self._vframe += 1
        with self._lock:
            self._frames += 1
        if self._vframe % 15 == 0:
            self._vidx.flush()

    def _disk_low(self) -> bool:
        """True (and nothing is written) while the drive has less than ``min_free_gb`` left: learn mode
        must never be the reason a disk fills up."""
        try:
            free = shutil.disk_usage(self.dir).free
        except OSError:
            free = None
        low = free is not None and free < self.min_free_gb * 1e9
        self._disk_checked_t = time.monotonic()
        if free is not None:
            self.free_gb = free / 1e9
        if low and not self.disk_low:
            log.warning("learn recording paused: only %.1f GB free", (free or 0) / 1e9)
            self.set_health("degraded", f"Learn mode paused: less than {self.min_free_gb:g} GB free on the drive")
        elif self.disk_low and not low:
            log.info("learn recording resumes: %.1f GB free", (free or 0) / 1e9)
            self.set_health("ok", "Learn mode: space is back, recording again")
        self.disk_low = low
        return low

    def poll_disk(self, min_interval_s: float = 5.0) -> None:
        """Look at the drive again if the last look is old. The recorder only checks when a frame
        arrives; with the game closed none does, and the dashboard would go on showing a pause (and a
        number) that stopped being true when the player freed some space."""
        if self._stop.is_set():
            return  # being stopped: its last word on health is "stopped", not "space is back"
        if time.monotonic() - self._disk_checked_t >= min_interval_s:
            self._disk_low()

    def _close_video(self) -> None:
        w, self._writer = self._writer, None
        if w is not None:
            w.release()
            if not self._vseg_active:
                self._idle_segs.append(self._vseg)
                self._trim_idle_tail()
        if self._vidx is not None:
            self._vidx.flush()

    def _trim_idle_tail(self) -> None:
        """Delete idle-only segments beyond the newest ``idle_keep_segments`` and take their lines out of
        the index, so the index always describes what is on disk. Never touches a segment that holds a
        full-rate frame. Runs on the thread that owns the video state (segment roll, or stop)."""
        keep = self.idle_keep_segments
        if keep is None:
            return
        dropped: set[int] = set()
        while len(self._idle_segs) > keep:
            seg = self._idle_segs.popleft()
            try:
                (self.dir / f"frames_{seg:03d}.mp4").unlink(missing_ok=True)
            except OSError:
                log.warning("could not delete idle segment %d", seg, exc_info=True)
                continue  # its index lines stay: they still describe a file on disk
            dropped.add(seg)
        if not dropped:
            return
        self.idle_segments_dropped += len(dropped)
        path = self.dir / FRAMES_IDX
        reopen = self._vidx is not None
        if self._vidx is not None:
            self._vidx.close()
            self._vidx = None
        try:
            names = {str(seg) for seg in dropped}
            lines = path.read_text(encoding="ascii").splitlines()
            keep = [ln for ln in lines if ln.split(",", 1)[0] not in names]
            tmp = path.with_name(FRAMES_IDX + ".tmp")
            with tmp.open("w", encoding="ascii") as f:
                f.writelines(ln + "\n" for ln in keep)
            tmp.replace(path)
        except OSError:
            # Readers skip frames whose segment file is gone, so a stale index is harmless.
            log.warning("could not rewrite %s after dropping idle segments", FRAMES_IDX, exc_info=True)
        finally:
            if reopen:
                self._vidx = path.open("a", encoding="ascii")

    # ------------------------------------------------------------------ audio
    def _write_audio(self, mono: np.ndarray, sr: int, ts_ns: int) -> None:
        if self._wav is None or sr != self._asr:
            self._close_audio()
            self._aseg += 1
            wav = wave.open(str(self.dir / f"audio_{self._aseg:03d}.wav"), "wb")  # noqa: SIM115 - long-lived
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(sr)
            self._wav, self._asr, self._asample = wav, sr, 0
        pcm = (np.clip(mono, -1.0, 1.0) * 32767.0).astype("<i2")
        self._wav.writeframesraw(pcm.tobytes())
        # Patch the RIFF sizes about once a second, so a crash or a killed process leaves a WAV whose
        # header covers everything but the last second (writeframesraw alone leaves it at zero).
        self._wav_unpatched += int(pcm.size)
        if self._wav_unpatched >= sr:
            self._wav.writeframes(b"")
            self._wav_unpatched = 0
        assert self._aidx is not None
        self._aidx.write(f"{self._aseg},{self._asample},{pcm.size},{ts_ns}\n")
        self._asample += int(pcm.size)
        with self._lock:
            self._asamples_total += int(pcm.size)
            self._asr_last = sr

    def _close_audio(self) -> None:
        w, self._wav = self._wav, None
        if w is not None:
            w.close()  # patches the RIFF sizes
        if self._aidx is not None:
            self._aidx.flush()

    # ------------------------------------------------------------------ introspection
    def stats(self) -> MediaStats:
        with self._lock:
            frames, samples, sr = self._frames, self._asamples_total, self._asr_last
        size = 0
        with contextlib.suppress(OSError):
            size = sum(p.stat().st_size for p in self.dir.glob("*") if p.suffix in (".mp4", ".wav"))
        return MediaStats(
            frames=frames,
            video_segments=self._vseg + 1,
            audio_s=samples / sr if sr else 0.0,
            audio_segments=self._aseg + 1,
            audio_dropped=self._adropped,
            bytes_written=size,
        )

    def _report(self) -> None:
        with self._lock:
            frames, samples, sr = self._frames, self._asamples_total, self._asr_last
        if frames - self._last_detail_frames < 150:  # ~every 10 s
            return
        self._last_detail_frames = frames
        audio_s = samples / sr if sr else 0.0
        detail = f"Learn mode: recorded {frames / max(self.fps, 1e-6) / 60:.1f} min video, {audio_s / 60:.1f} min audio"
        if self.audio_refused:
            # Not an error of this service, but the player should know why there is no sound to learn from.
            self.set_health(
                "degraded",
                detail + " - sound is not stored while the game's own audio cannot be captured separately",
            )
            return
        self.set_health("ok", detail)


def read_frames_index(session_dir: Path) -> list[tuple[int, int, int]]:
    """(segment, frame_index, ts_ns) per recorded video frame, in recording order."""
    return _read_idx(session_dir / FRAMES_IDX, 3)  # type: ignore[return-value]


def read_audio_index(session_dir: Path) -> list[tuple[int, int, int, int]]:
    """(segment, sample_offset, n_samples, ts_ns) per recorded audio block."""
    return _read_idx(session_dir / AUDIO_IDX, 4)  # type: ignore[return-value]


def _read_idx(path: Path, n: int) -> list[tuple[int, ...]]:
    out: list[tuple[int, ...]] = []
    if not path.exists():
        return out
    for line in path.read_text(encoding="ascii").splitlines():
        parts = line.split(",")
        if len(parts) == n:
            try:
                out.append(tuple(int(p) for p in parts))
            except ValueError:
                continue  # a torn last line after a crash
    return out
