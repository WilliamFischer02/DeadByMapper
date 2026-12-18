"""Read access to one recorded session: events, video frames, audio and trial boundaries.

All times are ``ts_ns`` on the session's monotonic clock (the same clock on events, frames and audio
blocks), so a learner can ask "what did the screen show 0.4 s after this key press" directly.
"""

from __future__ import annotations

import contextlib
import json
import wave
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, TypeVar

import numpy as np

from ..core.events import (
    Event,
    MapCleared,
    MapIdentified,
    MatchState,
    MatchStateChanged,
    PlayerStatus,
    PlayerStatusObserved,
)
from ..recording.events_file import has_events
from ..recording.media import read_audio_index, read_frames_index
from ..recording.replayer import read_events

E = TypeVar("E", bound=Event)
READ_THROUGH = 12  # a forward skip up to this many frames is decoded through, not sought (key frames ~12 apart)


@dataclass(frozen=True, slots=True)
class Trial:
    """One trial inside a session, from the first IN_MATCH state to the state that ended it."""

    index: int
    start_ns: int
    end_ns: int
    map_id: str | None = None
    outcome: str = ""  # "" unknown | "escaped" | "dead"

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1e9


class SessionData:
    def __init__(self, session_dir: Path) -> None:
        self.dir = session_dir
        self.id = session_dir.name
        self._caps: dict[int, Any] = {}
        self._next_frame: dict[int, int] = {}  # per open segment: index the decoder will return next

    # ------------------------------------------------------------------ meta + events
    @cached_property
    def meta(self) -> dict[str, Any]:
        path = self.dir / "meta.json"
        try:
            return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        except (OSError, ValueError):
            return {}

    @property
    def game_settings(self) -> dict[str, str]:
        gs = self.meta.get("game_settings")
        return gs if isinstance(gs, dict) else {}

    @cached_property
    def events(self) -> list[Event]:
        """Every recorded event in publish order (including derived ones such as PoseEstimate)."""
        if not has_events(self.dir):
            return []
        out: list[Event] = []
        with contextlib.suppress(ValueError, KeyError):  # a torn last line after a crash: keep the rest
            for e in read_events(self.dir, skip_types=()):
                out.append(e)
        return out

    def events_of(self, kind: type[E], start_ns: int | None = None, end_ns: int | None = None) -> list[E]:
        return [
            e
            for e in self.events
            if isinstance(e, kind)
            and (start_ns is None or e.ts_ns >= start_ns)
            and (end_ns is None or e.ts_ns <= end_ns)
        ]

    # ------------------------------------------------------------------ media indexes
    @cached_property
    def frames_index(self) -> list[tuple[int, int, int]]:
        return read_frames_index(self.dir)

    @cached_property
    def _frame_ts(self) -> list[int]:
        return [ts for _seg, _i, ts in self.frames_index]

    @cached_property
    def audio_index(self) -> list[tuple[int, int, int, int]]:
        return read_audio_index(self.dir)

    @property
    def has_video(self) -> bool:
        # first and last indexed segment: idle segments in between may have been dropped, and the raw
        # media of a whole session is pruned in one go
        segs = {f[0] for f in (*self.frames_index[:1], *self.frames_index[-1:])}
        return any((self.dir / f"frames_{seg:03d}.mp4").exists() for seg in segs)

    @cached_property
    def audio_game_only(self) -> bool:
        """True if the recorded sound is the game's own (process loopback). Sessions recorded after
        2026-11-10 say so in their meta; older ones are judged from the audio service's recorded health
        (a "device loopback" line means other apps' audio may be mixed in -> never learn from it)."""
        media = self.meta.get("media")
        if isinstance(media, dict) and media.get("audio_source"):
            return media.get("audio_source") == "process"
        from ..core.events import ServiceHealth

        first_process_ns: int | None = None
        for e in self.events_of(ServiceHealth):
            if e.service != "audio.heartbeat":
                continue
            if e.detail.startswith("device loopback"):
                return False
            if first_process_ns is None and e.detail.startswith("process loopback"):
                first_process_ns = e.ts_ns
        if first_process_ns is None:
            return False  # nothing vouches for where the sound came from
        # Sound recorded before the first "process loopback" report cannot be vouched for either (the
        # service may have been on a device fallback before this recording began).
        first_audio_ns = self.audio_index[0][3] if self.audio_index else None
        return first_audio_ns is None or first_audio_ns >= first_process_ns

    @property
    def has_audio(self) -> bool:
        return bool(self.audio_index) and (self.dir / f"audio_{self.audio_index[0][0]:03d}.wav").exists()

    @cached_property
    def start_ns(self) -> int:
        starts = [idx[0][-1] for idx in (self.frames_index, self.audio_index) if idx]
        if self.events:
            starts.append(self.events[0].ts_ns)
        return min(starts) if starts else 0

    @cached_property
    def end_ns(self) -> int:
        ends = [idx[-1][-1] for idx in (self.frames_index, self.audio_index) if idx]
        if self.events:
            ends.append(self.events[-1].ts_ns)
        return max(ends) if ends else 0

    @property
    def duration_s(self) -> float:
        return (self.end_ns - self.start_ns) / 1e9

    def media_bytes(self) -> int:
        return sum(p.stat().st_size for p in self.dir.glob("*") if p.suffix in (".mp4", ".wav"))

    # ------------------------------------------------------------------ video
    def frame_index_at(self, ts_ns: int) -> int | None:
        """Index (into ``frames_index``) of the recorded frame nearest to ``ts_ns``."""
        ts = self._frame_ts
        if not ts:
            return None
        k = bisect_left(ts, ts_ns)
        if k == 0:
            return 0
        if k == len(ts):
            return len(ts) - 1
        return k if ts[k] - ts_ns < ts_ns - ts[k - 1] else k - 1

    def read_frame(self, k: int) -> np.ndarray | None:
        """BGR image of recorded frame ``k`` (index into ``frames_index``)."""
        import cv2

        seg, i, _ts = self.frames_index[k]
        cap = self._caps.get(seg)
        if cap is None:
            self.close()  # one open segment at a time
            cap = self._caps[seg] = cv2.VideoCapture(str(self.dir / f"frames_{seg:03d}.mp4"))
            self._next_frame[seg] = 0
        nxt = self._next_frame.get(seg, 0)
        if nxt < i <= nxt + READ_THROUGH:
            # a short skip forward (a thinned read, the next frame pair): decode through it - a seek costs about 8 ms
            # and decodes from the key frame anyway. The same frames: seeking is frame-exact on these files (checked on
            # 547 frames of two sessions, docs/research/2026-12-17/core.md)
            if not all(cap.grab() for _ in range(i - nxt)):
                cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # a frame that would not decode: never an earlier one under ``i``
        elif nxt != i:
            cap.set(cv2.CAP_PROP_POS_FRAMES, i)  # sequential reads skip the (slow) seek
        ok, img = cap.read()
        self._next_frame[seg] = i + 1
        return img if ok else None

    def frame_at(self, ts_ns: int) -> tuple[int, np.ndarray] | None:
        """(ts_ns of the frame, BGR image) nearest to ``ts_ns``."""
        k = self.frame_index_at(ts_ns)
        if k is None:
            return None
        img = self.read_frame(k)
        return None if img is None else (self.frames_index[k][2], img)

    def iter_frames(
        self, start_ns: int | None = None, end_ns: int | None = None, *, every_s: float = 0.0
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Recorded frames between two times, in order; ``every_s`` thins them (0 = every frame)."""
        ts = self._frame_ts
        lo = 0 if start_ns is None else bisect_left(ts, start_ns)
        hi = len(ts) if end_ns is None else bisect_right(ts, end_ns)
        next_ts = -1
        step_ns = int(every_s * 1e9)
        for k in range(lo, hi):
            if ts[k] < next_ts:
                continue
            img = self.read_frame(k)
            if img is None:
                continue
            next_ts = ts[k] + step_ns
            yield ts[k], img

    def close(self) -> None:
        for cap in self._caps.values():
            cap.release()
        self._caps.clear()
        self._next_frame.clear()

    # ------------------------------------------------------------------ audio
    def audio(self, start_ns: int, end_ns: int) -> tuple[np.ndarray, int]:
        """Mono float32 samples recorded between two times and their sample rate.

        A block's index time is the arrival of its LAST sample; the returned array starts at the first
        sample of the first block overlapping the window (use ``audio_time_of`` for exact alignment).
        """
        chunks: list[np.ndarray] = []
        sr_out = 0
        for seg, blocks in self._audio_by_segment.items():
            path = self.dir / f"audio_{seg:03d}.wav"
            if not path.exists():
                continue
            with wave.open(str(path), "rb") as w:
                sr = w.getframerate()
                sel = [(off, n) for off, n, ts in blocks if ts >= start_ns and ts - int(n * 1e9 / sr) <= end_ns]
                if not sel:
                    continue
                first, last = sel[0][0], sel[-1][0] + sel[-1][1]
                w.setpos(min(first, w.getnframes()))
                pcm = np.frombuffer(w.readframes(max(last - first, 0)), dtype="<i2")
            chunks.append(pcm.astype(np.float32) / 32768.0)
            sr_out = sr
        if not chunks:
            return np.zeros(0, np.float32), sr_out or 48_000
        return np.concatenate(chunks), sr_out

    @cached_property
    def _audio_by_segment(self) -> dict[int, list[tuple[int, int, int]]]:
        by: dict[int, list[tuple[int, int, int]]] = {}
        for seg, off, n, ts in self.audio_index:
            by.setdefault(seg, []).append((off, n, ts))
        return by

    def audio_start_ns(self, start_ns: int) -> int | None:
        """Session time of the first sample ``audio(start_ns, ...)`` returns (None without audio)."""
        for _seg, blocks in self._audio_by_segment.items():
            path = self.dir / f"audio_{_seg:03d}.wav"
            if not path.exists():
                continue
            with wave.open(str(path), "rb") as w:
                sr = w.getframerate()
            for _off, n, ts in blocks:
                if ts >= start_ns:
                    return ts - int(n * 1e9 / sr)
        return None

    # ------------------------------------------------------------------ trials
    @cached_property
    def trials(self) -> list[Trial]:
        """Trials according to the RECORDED match states (what the app believed live). Learners that
        re-derive states from the video publish their own, better boundaries as evidence."""
        trials: list[Trial] = []
        start: int | None = None
        for e in self.events_of(MatchStateChanged):
            if e.state == MatchState.IN_MATCH and start is None:
                start = e.ts_ns
            elif e.state != MatchState.IN_MATCH and start is not None:
                trials.append(self._trial(len(trials), start, e.ts_ns))
                start = None
        if start is not None:
            trials.append(self._trial(len(trials), start, self.end_ns))
        return trials

    def _trial(self, index: int, start_ns: int, end_ns: int) -> Trial:
        # The last word before the trial ended, in RECORDED order (a title frame analysed late carries an
        # earlier timestamp than the state change it follows): a map, or "the old map no longer applies".
        map_id = None
        for e in self.events:
            if e.ts_ns > end_ns:
                continue
            if isinstance(e, MapIdentified):
                map_id = e.map_id
            elif isinstance(e, MapCleared):
                map_id = None
        outcome = ""
        for s in self.events_of(PlayerStatusObserved, start_ns, end_ns):
            if s.status == PlayerStatus.DEAD:
                outcome = "dead"
            elif s.status == PlayerStatus.ESCAPED:
                outcome = "escaped"
        return Trial(index, start_ns, end_ns, map_id, outcome)
