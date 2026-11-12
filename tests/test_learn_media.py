"""Learn-mode media capture: frames + audio land next to events.jsonl with usable indexes."""

from __future__ import annotations

import itertools
import time
import wave

import numpy as np
import pytest

from deadbymapper.audio.blocks import AudioBlock
from deadbymapper.audio.heartbeat import HeartbeatAnalyzer
from deadbymapper.audio.pipeline import HeartbeatPipeline
from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock, MonotonicClock
from deadbymapper.learning.session import SessionData
from deadbymapper.recording.media import MediaRecorder, read_audio_index, read_frames_index

cv2 = pytest.importorskip("cv2")


def _wait_for(pred, timeout_s: float = 5.0) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(0.01)
    return False


def _frame(i: int, w: int = 320, h: int = 180) -> np.ndarray:
    img = np.zeros((h, w, 3), np.uint8)
    img[:, : (i * 7) % w] = (40, 90, 200)
    return img


def test_video_frames_are_recorded_paced_indexed_and_readable(tmp_path):
    bus = EventBus(synchronous=True)
    mailbox = FrameMailbox()
    rec = MediaRecorder(bus, MonotonicClock(), tmp_path, mailbox, fps=10.0, max_width=160)
    rec.start()
    try:
        # 30 fps source for 1 s of timestamps -> ~10 recorded frames (every third one).
        for i in range(30):
            before = rec.stats().frames
            mailbox.put(Frame(ts_ns=i * 33_333_333, image=_frame(i)))
            if i % 3 == 0:
                assert _wait_for(lambda b=before: rec.stats().frames > b)
            else:
                time.sleep(0.02)
    finally:
        rec.stop()
    idx = read_frames_index(tmp_path)
    assert 9 <= len(idx) <= 11
    assert [i for _seg, i, _ts in idx] == list(range(len(idx)))
    assert all(b[2] - a[2] >= 90_000_000 for a, b in itertools.pairwise(idx))
    cap = cv2.VideoCapture(str(tmp_path / "frames_000.mp4"))
    try:
        ok, img = cap.read()
        assert ok and img.shape[:2] == (90, 160)  # downscaled to max_width, even dimensions
        assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == len(idx)
    finally:
        cap.release()


def test_a_new_video_segment_starts_when_the_frame_size_changes(tmp_path):
    bus = EventBus(synchronous=True)
    mailbox = FrameMailbox()
    rec = MediaRecorder(bus, MonotonicClock(), tmp_path, mailbox, fps=30.0, max_width=640)
    rec.start()
    try:
        for i, (w, h) in enumerate([(320, 180), (320, 180), (301, 171), (301, 171)]):
            mailbox.put(Frame(ts_ns=i * 100_000_000, image=_frame(i, w, h)))
            assert _wait_for(lambda n=i + 1: rec.stats().frames == n)
    finally:
        rec.stop()
    assert [seg for seg, _i, _ts in read_frames_index(tmp_path)] == [0, 0, 1, 1]
    cap = cv2.VideoCapture(str(tmp_path / "frames_001.mp4"))
    try:
        ok, img = cap.read()
        assert ok and img.shape[:2] == (170, 300)  # odd sizes are trimmed to even ones
    finally:
        cap.release()


def test_audio_is_written_as_wav_at_the_source_rate_through_the_pipeline_raw_tap(tmp_path):
    bus = EventBus(synchronous=True)
    clock = ManualClock()
    rec = MediaRecorder(bus, clock, tmp_path, None)
    pipeline = HeartbeatPipeline(clock, HeartbeatAnalyzer(), lambda _obs: None)
    pipeline.raw_taps.append(rec.audio_tap)
    pipeline.set_source_rate(48_000)
    rec.start()
    try:
        t = np.arange(480, dtype=np.float32) / 48_000.0
        tone = (0.5 * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
        # blocks NOT tagged as the game's own stream (device loopback, any fallback) never reach storage
        for i in range(20):
            pipeline.process_block(AudioBlock(ts_ns=1 + i, mono=tone))
        time.sleep(0.2)
        assert rec.stats().audio_s == 0.0
        for i in range(100):  # 1 s in 10 ms blocks captured from the game's own stream
            pipeline.process_block(AudioBlock(ts_ns=(i + 1) * 10_000_000, mono=tone, game_only=True))
        assert _wait_for(lambda: rec.stats().audio_s >= 0.999)
    finally:
        rec.stop()
    with wave.open(str(tmp_path / "audio_000.wav"), "rb") as w:
        assert (w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()) == (1, 2, 48_000, 48_000)
        pcm = np.frombuffer(w.readframes(480), dtype="<i2")
    assert abs(int(np.abs(pcm).max()) - 16383) <= 2  # 0.5 full scale survives the float -> PCM16 trip
    idx = read_audio_index(tmp_path)
    assert len(idx) == 100
    assert idx[0] == (0, 0, 480, 10_000_000) and idx[-1] == (0, 99 * 480, 480, 1_000_000_000)


def test_name_plates_are_blacked_out_in_stored_video_without_touching_the_live_frame(tmp_path):
    bus = EventBus(synchronous=True)
    mailbox = FrameMailbox()
    rec = MediaRecorder(bus, MonotonicClock(), tmp_path, mailbox, fps=30.0, mask=((0.25, 0.5, 0.5, 0.25),))
    live = np.full((180, 320, 3), 200, np.uint8)  # what live perception is looking at
    rec.start()
    try:
        mailbox.put(Frame(ts_ns=0, image=live))
        assert _wait_for(lambda: rec.stats().frames == 1)
    finally:
        rec.stop()
    assert int(live.min()) == 200  # the shared frame was not modified
    cap = cv2.VideoCapture(str(tmp_path / "frames_000.mp4"))
    try:
        ok, img = cap.read()
    finally:
        cap.release()
    assert ok
    assert img[100:130, 100:220].mean() < 20  # inside the mask: black
    assert img[20:60, 20:300].mean() > 180 and img[150:175, 20:300].mean() > 180  # outside: untouched


def test_the_drive_is_looked_at_again_only_now_and_then_and_never_by_a_stopped_recorder(tmp_path, monkeypatch):
    """The dashboard asks 30 times a second (`App.learn_view` -> `poll_disk`): one look per five seconds,
    also when the look fails, and none once the recorder is stopping."""
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    looks = [0]
    fail = [False]

    def disk_usage(_p):
        looks[0] += 1
        if fail[0]:
            raise OSError("drive gone")
        return usage(10**12, 5 * 10**11, 5 * 10**11)

    monkeypatch.setattr(shutil, "disk_usage", disk_usage)
    rec = MediaRecorder(EventBus(synchronous=True), MonotonicClock(), tmp_path, None)
    rec.start()  # one look when it starts
    try:
        assert looks[0] == 1
        for _ in range(50):
            rec.poll_disk()
        assert looks[0] == 1  # the last look is fresh
        rec._disk_checked_t -= 6.0  # six seconds later
        for _ in range(50):
            rec.poll_disk()
        assert looks[0] == 2
        fail[0] = True
        rec._disk_checked_t -= 6.0
        for _ in range(50):
            rec.poll_disk()
        assert looks[0] == 3 and rec.disk_low is False  # a failed look is a look: no retry storm
    finally:
        rec.stop()
    rec._disk_checked_t -= 60.0
    rec.poll_disk()
    assert looks[0] == 3  # stopped: it does not look, and cannot report "space is back" after "stopped"


def test_recording_pauses_instead_of_filling_the_disk(tmp_path, monkeypatch):
    import shutil
    from collections import namedtuple

    usage = namedtuple("usage", "total used free")
    free = [1_000_000_000]  # 1 GB free: below the 5 GB floor
    monkeypatch.setattr(shutil, "disk_usage", lambda _p: usage(10**12, 10**12 - free[0], free[0]))
    bus = EventBus(synchronous=True)
    mailbox = FrameMailbox()
    rec = MediaRecorder(bus, MonotonicClock(), tmp_path, mailbox, fps=30.0)
    rec.start()
    try:
        mailbox.put(Frame(ts_ns=0, image=_frame(0)))
        assert _wait_for(lambda: rec.disk_low)
        rec.audio_tap(np.zeros(480, np.float32), 48_000, 1)
        time.sleep(0.2)
        assert rec.stats().frames == 0 and rec.stats().audio_s == 0.0 and not list(tmp_path.glob("*.mp4"))
        free[0] = 50_000_000_000  # space is back: the next frame is recorded
        mailbox.put(Frame(ts_ns=100_000_000, image=_frame(1)))
        assert _wait_for(lambda: rec.stats().frames == 1) and rec.disk_low is False
    finally:
        rec.stop()


def test_sound_that_is_not_the_games_own_is_never_stored(tmp_path):
    """Device loopback carries every app's audio (voice chat, music). Learn mode must refuse it."""
    bus = EventBus(synchronous=True)
    seen = []
    from deadbymapper.core.events import ServiceHealth

    bus.subscribe(ServiceHealth, seen.append)
    game_only = [False]
    mailbox = FrameMailbox()
    rec = MediaRecorder(bus, MonotonicClock(), tmp_path, mailbox, fps=30.0, audio_allowed=lambda: game_only[0])
    rec.start()
    try:
        block = np.full(480, 0.25, np.float32)
        for i in range(50):
            rec.audio_tap(block, 48_000, i * 10_000_000)
        time.sleep(0.3)
        assert rec.stats().audio_s == 0.0 and rec.audio_refused == 50
        assert not list(tmp_path.glob("audio_*.wav")) and read_audio_index(tmp_path) == []
        rec._last_detail_frames = -10_000  # force the next health report
        rec._report()
        assert seen[-1].status == "degraded" and "not stored" in seen[-1].detail
        game_only[0] = True  # the game's own stream is back: recording resumes
        for i in range(50):
            rec.audio_tap(block, 48_000, (60 + i) * 10_000_000)
        assert _wait_for(lambda: rec.stats().audio_s >= 0.499)
    finally:
        rec.stop()
    assert len(read_audio_index(tmp_path)) == 50


def test_the_wav_header_is_kept_current_so_a_crash_loses_about_a_second(tmp_path):
    bus = EventBus(synchronous=True)
    rec = MediaRecorder(bus, ManualClock(), tmp_path, None)
    rec.start()
    try:
        block = np.zeros(4800, np.float32)  # 0.1 s
        for i in range(25):  # 2.5 s
            rec.audio_tap(block, 48_000, (i + 1) * 100_000_000)
        assert _wait_for(lambda: rec.stats().audio_s >= 2.499)
        # read the file as a crashed process would have left it: without closing the writer
        with wave.open(str(tmp_path / "audio_000.wav"), "rb") as w:
            assert w.getnframes() >= 2 * 48_000
    finally:
        rec.stop()


def test_audio_rate_change_starts_a_new_segment_and_drops_are_counted(tmp_path):
    bus = EventBus(synchronous=True)
    rec = MediaRecorder(bus, ManualClock(), tmp_path, None, audio_queue_blocks=4)
    block = np.zeros(160, np.float32)
    for i in range(10):  # not started: nothing drains, so the bounded queue drops the oldest
        rec.audio_tap(block, 16_000, i)
    assert rec.stats().audio_dropped == 6
    rec.start()
    try:
        assert _wait_for(lambda: rec.stats().audio_s > 0)
        rec.audio_tap(block, 44_100, 99)
        assert _wait_for(lambda: rec.stats().audio_segments == 2)
    finally:
        rec.stop()
    assert {seg for seg, *_ in read_audio_index(tmp_path)} == {0, 1}
    with wave.open(str(tmp_path / "audio_001.wav"), "rb") as w:
        assert w.getframerate() == 44_100


def test_menu_footage_is_a_short_rolling_tail_and_the_index_follows(tmp_path):
    """A game left in a menu must not grow the recording: of the idle trail only the newest whole
    segments stay, a segment holding even one full-rate frame is never deleted, and the index describes
    exactly what is on disk."""
    mailbox = FrameMailbox()
    rec = MediaRecorder(
        EventBus(synchronous=True),
        MonotonicClock(),
        tmp_path,
        mailbox,
        fps=10.0,
        idle_fps=10.0,
        max_width=160,
        segment_s=1.0,
        idle_keep_segments=2,
    )
    half = 500_000_000

    def put(k: int) -> None:  # frame k at k * 0.5 s: two frames per one-second segment
        before = rec.stats().frames
        mailbox.put(Frame(ts_ns=k * half, image=_frame(k)))
        assert _wait_for(lambda: rec.stats().frames > before)

    rec.start()
    try:
        rec.idle = True
        for k in range(10):  # segments 0..4: menu
            put(k)
        rec.idle = False
        for k in range(10, 13):  # segment 5 and the first frame of segment 6: a trial
            put(k)
        rec.idle = True
        for k in range(13, 24):  # the rest of segment 6, then segments 7..11: menu again
            put(k)
    finally:
        rec.stop()
    files = sorted(p.name for p in tmp_path.glob("frames_*.mp4"))
    assert files == ["frames_005.mp4", "frames_006.mp4", "frames_010.mp4", "frames_011.mp4"]
    assert rec.idle_segments_dropped == 8  # 0-4 and 7-9: menu segments that rolled out
    idx = read_frames_index(tmp_path)
    assert sorted({seg for seg, _i, _ts in idx}) == [5, 6, 10, 11] and len(idx) == 8
    assert [ts for _seg, _i, ts in idx] == [k * half for k in (10, 11, 12, 13, 20, 21, 22, 23)]
    assert not (tmp_path / "frames.idx.tmp").exists()
    s = SessionData(tmp_path)
    try:
        assert s.has_video and len(list(s.iter_frames())) == 8
        got = s.frame_at(0)  # before everything that is left: the nearest frame still on disk
        assert got is not None and got[0] == 10 * half
    finally:
        s.close()


def test_a_trial_is_never_trimmed_however_long_the_menus_around_it(tmp_path):
    mailbox = FrameMailbox()
    rec = MediaRecorder(
        EventBus(synchronous=True),
        MonotonicClock(),
        tmp_path,
        mailbox,
        fps=10.0,
        idle_fps=10.0,
        max_width=160,
        segment_s=1.0,
        idle_keep_segments=0,
    )
    half = 500_000_000
    rec.start()
    try:
        for k in range(40):
            rec.idle = not 10 <= k < 30  # frames 10..29 (segments 5..14) are the trial
            before = rec.stats().frames
            mailbox.put(Frame(ts_ns=k * half, image=_frame(k)))
            assert _wait_for(lambda b=before: rec.stats().frames > b)
    finally:
        rec.stop()
    kept = sorted(int(p.stem.split("_")[1]) for p in tmp_path.glob("frames_*.mp4"))
    assert kept == list(range(5, 15))  # with a zero tail not one menu segment stays, and every trial one does
    assert [ts // half for _seg, _i, ts in read_frames_index(tmp_path)] == list(range(10, 30))
