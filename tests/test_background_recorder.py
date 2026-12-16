"""The background recorder (``--recorder``, background_recorder.py): it records while the app is closed,
hands the live lock over when the app starts - to every app build, also one that only knows
``show.request`` and waits 4 s - comes back when the app closes, never digests, never writes settings.

The real-process tests run the recorder in DRY mode (``DBM_RECORDER_DRY``: no sensor at all, a synthetic
picture through the real recorders) with a throw-away ``DBM_USER_DIR``: nothing here looks at the game
(the owner may be playing on this machine) and nothing touches the player's folder.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import wave
from pathlib import Path

import numpy as np
import pytest

import deadbymapper.app as app_mod
from deadbymapper import learn_capture
from deadbymapper.app import App
from deadbymapper.background_recorder import BackgroundRecorder, status_text
from deadbymapper.capture.base import FrameMailbox
from deadbymapper.capture.frame import Frame
from deadbymapper.config.settings import Settings, settings_path
from deadbymapper.core.lifecycle import Service
from deadbymapper.core.single_instance import (
    RECORDER_STATUS,
    RECORDER_STOP,
    SHOW_REQUEST,
    InstanceLock,
    read_recorder_status,
    recorder_holds_lock,
)

ROOT = Path(__file__).resolve().parent.parent


def _wait_for(pred, timeout_s: float = 5.0, step: float = 0.02) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if pred():
            return True
        time.sleep(step)
    return bool(pred())


# --------------------------------------------------------------------------- the app in recorder mode
class _FakeCapture(Service):
    name = "capture.fake"

    def __init__(self, bus, clock) -> None:
        super().__init__(bus, clock)
        self.mailbox = FrameMailbox()


def _fake_live(self: App) -> None:
    self.capture = _FakeCapture(self.bus, self.clock)
    self.services.add(self.capture)


def _feed(app: App, n: int) -> None:
    for i in range(n):
        media = app.media
        before = media.stats().frames if media is not None else 0
        app.capture.mailbox.put(Frame(ts_ns=app.clock.now_ns(), image=np.full((90, 160, 3), 40 + i, np.uint8)))
        _wait_for(lambda m=media, b=before: m is None or m.stats().frames > b, 1.0)
        time.sleep(0.08)


def test_recorder_mode_records_whatever_the_settings_say_and_never_digests(monkeypatch):
    from deadbymapper.learning import worker

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)

    def no_worker(*_a, **_k):
        raise AssertionError("the recorder started a digest worker")

    monkeypatch.setattr(worker, "spawn", no_worker)
    settings = Settings()
    settings.learn.enabled = False  # the owner's switch is off: the recorder records anyway
    settings.record_sessions = True  # ... and an explicit --record session is the app's business
    app = App("live", settings, recorder=True)
    assert app.learn and app.recorder_mode and app.recorder is None
    assert app.digest not in app.services._services and app.digest.auto is False and app.digest.isolate is False
    app.start()
    try:
        assert app.media is not None and app.recorder is not None
        meta = json.loads((app.recorder.dir / "meta.json").read_text(encoding="utf-8"))
        assert meta["recorder"] is True and meta["learn"] is True and meta["mode"] == "live"
        _feed(app, 3)
        assert _wait_for(lambda: app.learn_view().recording)
        # nothing in the app can write the player's settings in this mode
        app.set_learn(False)
        app.set_learn(True)
        app.set_turn_rate_override(0.11)
        assert not settings_path().exists()
        # no digest ran: no knowledge ledger was written
        assert not (app.knowledge.root / "ledger.json").exists()
    finally:
        app.stop()
    assert not settings_path().exists()


def test_a_closed_gate_opens_no_session(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), recorder=True)
    allowed = [False]
    app.record_gate = lambda: allowed[0]
    app.start()
    try:
        assert app.media is None and app.recorder is None  # the hand-over has begun: nothing opens
        allowed[0] = True
        app.learning.start()
        assert app.media is not None
        app.end_recording()
        assert app.media is None and app.recorder is None
    finally:
        app.stop()


def test_the_app_digests_what_the_recorder_made_and_its_budget_counts_it(monkeypatch):
    from deadbymapper.learning import digest as dg
    from deadbymapper.learning.service import LearnService

    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    rec = App("live", Settings(), recorder=True)
    rec.start()
    try:
        session = rec.recorder.dir
        _feed(rec, 4)
    finally:
        rec.stop()
    assert (session / "frames_000.mp4").exists()
    assert session in dg.pending_sessions(rec.knowledge)  # closed: the app's digest takes it
    assert dg.media_bytes() >= (session / "frames_000.mp4").stat().st_size  # ... and the media budget counts it
    # the app's digest (in-process here) learns from it like from its own sessions
    service = LearnService(rec.bus, rec.clock, store=rec.knowledge, auto=True, isolate=False)
    assert service.step()
    assert session.name in rec.knowledge.ledger()["sessions"]


# --------------------------------------------------------------------------- the runner, with stand-ins
class _Lock:
    """Stands in for the live mutex, with a log of who did what."""

    def __init__(self, events: list[str]) -> None:
        self.events, self.held, self.taken_by_app = events, False, False

    def acquire(self) -> bool:
        if self.taken_by_app:
            return False
        if not self.held:
            self.events.append("acquire")
        self.held = True
        return True

    def release(self) -> None:
        if self.held:
            self.events.append("release")
        self.held = False


class _Host:
    def __init__(self, events: list[str], gate, build_s: float = 0.0) -> None:
        if build_s:
            time.sleep(build_s)
        self.events, self.gate, self.recording = events, gate, False
        events.append("build")

    def start(self) -> None:
        self.events.append("start")
        if self.gate():
            self.recording = True
            self.events.append("session")

    def end_recording(self) -> None:
        if self.recording:
            self.events.append("closed")
        self.recording = False

    def stop(self) -> None:
        self.end_recording()
        self.events.append("stop")

    def info(self) -> dict:
        return {"session": "S1" if self.recording else "", "recorded_min": 1.5, "in_trial": True, "paused": ""}


def _runner(tmp_path: Path, events: list[str], game: list[bool], build_s: float = 0.0) -> BackgroundRecorder:
    return BackgroundRecorder(
        tmp_path,
        host_factory=lambda gate: _Host(events, gate, build_s),
        is_game_running=lambda: game[0],
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.02,
        poll_hold_s=0.01,
        game_check_s=0.05,
        status_every_s=0.05,
        after_handover_s=0.1,
    )


def _start(r: BackgroundRecorder) -> threading.Thread:
    t = threading.Thread(target=r.run, daemon=True)
    t.start()
    return t


def test_no_game_no_lock_and_a_stale_stop_request_is_ignored(tmp_path):
    events: list[str] = []
    (tmp_path / RECORDER_STOP).write_text("stop")  # left by an earlier stop: must not end this copy
    r = _runner(tmp_path, events, [False])
    t = _start(r)
    try:
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "waiting_for_game")
        time.sleep(0.1)
        assert t.is_alive() and events == []  # the app may start as if the recorder were not there
        assert not (read_recorder_status(tmp_path) or {}).get("holds_lock")
    finally:
        (tmp_path / RECORDER_STOP).write_text("stop")
        t.join(5)
    assert not t.is_alive() and read_recorder_status(tmp_path)["state"] == "stopped"
    assert not (tmp_path / RECORDER_STOP).exists()


def test_a_status_time_rounded_into_the_future_still_counts(tmp_path):
    """The recorder writes its time rounded to 0.1 s: half of all fresh statuses lay up to 0.05 s ahead."""
    import json

    from deadbymapper.core.single_instance import RECORDER_STATUS, RECORDER_STATUS_FRESH_S

    (tmp_path / RECORDER_STATUS).write_text(json.dumps({"holds_lock": True, "updated_unix": 1000.1}), encoding="utf-8")
    assert recorder_holds_lock(tmp_path, now=1000.06)
    assert not recorder_holds_lock(tmp_path, now=1000.1 + RECORDER_STATUS_FRESH_S + 1)
    assert not recorder_holds_lock(tmp_path, now=900.0)


def test_a_launch_gets_the_lock_after_the_session_is_closed_and_finds_its_request_still_there(tmp_path):
    events: list[str] = []
    game = [True]
    r = _runner(tmp_path, events, game)
    t = _start(r)
    try:
        assert _wait_for(lambda: "session" in events)
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("session") == "S1")
        assert recorder_holds_lock(tmp_path)  # a new app build waits longer for it
        r.lock.taken_by_app = True  # from the moment it is free, the launch holds it
        (tmp_path / SHOW_REQUEST).write_text("show\n")
        assert _wait_for(lambda: "release" in events)
        # closed FIRST, then the lock: nothing of the recorder's is open when the app starts
        assert events.index("closed") < events.index("release")
        assert (tmp_path / SHOW_REQUEST).exists()  # the waiting launch removes it, not the recorder
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "waiting_for_app")
        doc = read_recorder_status(tmp_path)
        assert doc["handovers"] == 1 and doc["last_handover"]["in_trial"] is True and not doc["holds_lock"]
        assert doc["last_handover"]["session"] == "S1"
        # the app runs: the recorder waits (no second session, no second lock)
        (tmp_path / SHOW_REQUEST).unlink()
        time.sleep(0.3)
        assert events.count("acquire") == 1 and events.count("session") == 1
        # the app closes: the recorder takes over by itself
        r.lock.taken_by_app = False
        assert _wait_for(lambda: events.count("session") == 2)
    finally:
        r.request_stop()
        t.join(5)
    assert events[-2:] == ["release", "stop"] or events[-3:] == ["closed", "release", "stop"]


def test_a_launch_during_the_pipeline_build_gets_the_lock_at_once_and_nothing_starts(tmp_path):
    events: list[str] = []
    r = _runner(tmp_path, events, [True], build_s=0.5)
    t = _start(r)
    try:
        assert _wait_for(lambda: "acquire" in events)
        r.lock.taken_by_app = True
        t0 = time.monotonic()
        (tmp_path / SHOW_REQUEST).write_text("show\n")
        assert _wait_for(lambda: "release" in events, 2.0)
        assert time.monotonic() - t0 < 0.4  # before the 0.5 s build is over
        assert _wait_for(lambda: "build" in events)
        time.sleep(0.2)
        assert "start" not in events and "session" not in events
    finally:
        r.request_stop()
        t.join(5)


def test_the_game_closing_ends_the_session_and_frees_the_lock(tmp_path):
    events: list[str] = []
    game = [True]
    r = _runner(tmp_path, events, game)
    t = _start(r)
    try:
        assert _wait_for(lambda: "session" in events)
        game[0] = False
        assert _wait_for(lambda: "release" in events)
        assert events.index("closed") < events.index("release")
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "waiting_for_game")
        assert not r.lock.held
    finally:
        r.request_stop()
        t.join(5)


def test_a_stale_show_request_is_cleared_instead_of_handing_over_for_ever(tmp_path):
    events: list[str] = []
    req = tmp_path / SHOW_REQUEST
    req.write_text("show\n")
    old = time.time() - 120
    os.utime(req, (old, old))
    r = _runner(tmp_path, events, [True])
    t = _start(r)
    try:
        assert _wait_for(lambda: "session" in events)
        assert not req.exists() and "release" not in events
    finally:
        r.request_stop()
        t.join(5)


def test_status_text_says_running_or_not_and_what_is_recorded(tmp_path):
    now = time.time()
    (tmp_path / RECORDER_STATUS).write_text(
        json.dumps(
            {
                "pid": 42,
                "version": "1.2.3",
                "state": "recording",
                "holds_lock": True,
                "session": "2026-12-15_220000",
                "recorded_min": 12.34,
                "in_trial": True,
                "since_unix": now - 60,
                "updated_unix": now - 2,
                "sessions_started": 3,
                "handovers": 1,
                "last_handover": {"unix": now - 600, "ms": 640, "in_trial": False, "session": "x"},
            }
        )
    )
    text, running = status_text(tmp_path, running=True, now=now)
    assert running and "RUNNING (pid 42" in text and "2026-12-15_220000, 12.3 min recorded" in text
    assert "a trial is running" in text and "free disk:" in text and "640 ms" in text
    assert recorder_holds_lock(tmp_path, now=now)
    assert not recorder_holds_lock(tmp_path, now=now + 120)  # a crashed recorder's word expires
    text, running = status_text(tmp_path, running=False, now=now)
    assert not running and "not running (last state: recording" in text


def test_a_new_app_waits_longer_only_while_the_recorder_holds_the_lock(tmp_path, monkeypatch):
    import deadbymapper.core.single_instance as si

    seen: list[float] = []

    class Lock:
        def acquire(self) -> bool:
            return False

    real_sleep = time.sleep
    monkeypatch.setattr(si.time, "sleep", lambda _s: real_sleep(0))
    clock = [0.0]

    def mono() -> float:
        clock[0] += 0.5
        return clock[0]

    monkeypatch.setattr(si.time, "monotonic", mono)
    assert si.second_launch(tmp_path, Lock()) == "stuck"
    seen.append(clock[0])
    (tmp_path / RECORDER_STATUS).write_text(json.dumps({"holds_lock": True, "updated_unix": time.time()}))
    clock[0] = 0.0
    assert si.second_launch(tmp_path, Lock()) == "stuck"
    seen.append(clock[0])
    assert seen[0] <= si.ANSWER_TIMEOUT_S + 1.0 and seen[1] >= si.RECORDER_HANDOVER_TIMEOUT_S


# --------------------------------------------------------------------------- two real processes
# What an installed app build that knows nothing of the recorder does when the lock is taken (30bb409:
# show.request, poll, 4 s), as a separate process that then holds the lock like a running app.
_OLD_APP = r"""
import contextlib, sys, time
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from deadbymapper.core.single_instance import InstanceLock
user_dir, hold_s, flavour = Path(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
lock = InstanceLock(user_dir)
t0 = time.monotonic()
if lock.acquire():
    outcome = "free"
elif flavour == "new":
    from deadbymapper.core.single_instance import second_launch
    outcome = second_launch(user_dir, lock)
else:  # 30bb409's second_launch, verbatim in behaviour
    path = user_dir / "show.request"
    path.write_text("show\n", encoding="utf-8")
    end = time.monotonic() + 4.0
    while True:
        if not path.exists():
            outcome = "shown"; break
        if lock.acquire():
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            outcome = "start"; break
        if time.monotonic() >= end:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            outcome = "stuck"; break
        time.sleep(0.1)
print(f"{outcome} {time.monotonic() - t0:.2f}", flush=True)
if outcome in ("start", "free"):
    time.sleep(hold_s)  # the app runs
    lock.release()
"""


def _env(user: Path) -> dict[str, str]:
    env = dict(os.environ)
    env.update(
        {
            "DBM_USER_DIR": str(user),
            "DBM_RECORDER_DRY": "1",
            "PYTHONPATH": str(ROOT / "src"),
            "OMP_NUM_THREADS": "2",
            "OPENBLAS_NUM_THREADS": "2",
            "MKL_NUM_THREADS": "2",
        }
    )
    return env


def _spawn_recorder(user: Path) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-m", "deadbymapper", "--recorder"],
        env=_env(user),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _app(user: Path, hold_s: float, flavour: str) -> subprocess.Popen:
    return subprocess.Popen(
        [sys.executable, "-c", _OLD_APP, str(ROOT / "src"), str(user), str(hold_s), flavour],
        env=_env(user),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )


def _status(user: Path) -> dict:
    return read_recorder_status(user) or {}


def _sessions(user: Path) -> list[Path]:
    root = user / "recordings"
    return sorted(p for p in root.iterdir() if p.is_dir()) if root.exists() else []


def _finalised(session: Path) -> None:
    """The session a hand-over closed is whole: events released, WAV header written, video readable."""
    import cv2

    from deadbymapper.learning.digest import being_written

    assert not being_written(session)
    wavs = sorted(session.glob("audio_*.wav"))
    assert wavs, "no sound was stored"
    with wave.open(str(wavs[-1])) as w:
        assert w.getnframes() > 0
    videos = sorted(session.glob("frames_*.mp4"))
    assert videos, "no picture was stored"
    cap = cv2.VideoCapture(str(videos[-1]))
    try:
        ok, _ = cap.read()
        assert ok, f"{videos[-1].name} is not readable"
    finally:
        cap.release()


def _stop(proc: subprocess.Popen, user: Path, timeout_s: float = 20.0) -> int:
    (user / RECORDER_STOP).write_text("stop\n")
    try:
        return proc.wait(timeout=timeout_s)
    except subprocess.TimeoutExpired:
        proc.kill()  # our own test process, never a user's
        proc.wait(5)
        raise


@pytest.mark.windows_only
@pytest.mark.parametrize("flavour", ["old", "new"])
def test_hand_over_both_ways_between_two_real_processes(tmp_path, flavour):
    user = tmp_path / "user"
    user.mkdir()
    settings_file = user / "settings.json"
    settings_file.write_text('{"learn": {"enabled": false}}', encoding="utf-8")
    before = (settings_file.read_bytes(), settings_file.stat().st_mtime_ns)
    rec = _spawn_recorder(user)
    try:
        assert _wait_for(lambda: _status(user).get("state") == "waiting_for_game", 30, 0.1), rec.stderr
        probe = InstanceLock(user)
        assert probe.acquire(), "the recorder must not hold the live lock while the game is not running"
        probe.release()
        (user / "dry.game").write_text("running")
        assert _wait_for(lambda: _status(user).get("state") == "recording" and _status(user).get("session"), 30, 0.1)
        first = _status(user)["session"]
        time.sleep(1.5)  # a second of picture and sound
        app = _app(user, hold_s=4.0, flavour=flavour)
        out = app.stdout.readline().split()
        assert out and out[0] == "start", (out, app.stderr.read() if app.poll() is not None else "")
        assert float(out[1]) < 3.0  # an old build gives up after 4 s
        _finalised(user / "recordings" / first)
        assert _wait_for(lambda: _status(user).get("state") == "waiting_for_app", 10, 0.1)
        assert not _status(user)["holds_lock"] and _status(user)["handovers"] == 1
        app.wait(15)
        assert not (user / SHOW_REQUEST).exists()
        # the app closed: the recorder comes back by itself with a new session
        assert _wait_for(
            lambda: _status(user).get("state") == "recording" and _status(user).get("session") not in ("", first),
            30,
            0.1,
        )
        assert _stop(rec, user) == 0
    finally:
        if rec.poll() is None:
            rec.kill()
            rec.wait(5)
    assert _status(user)["state"] == "stopped" and not (user / RECORDER_STOP).exists()
    for s in _sessions(user):
        _finalised(s)
    assert (settings_file.read_bytes(), settings_file.stat().st_mtime_ns) == before  # never written
    assert not (user / "knowledge" / "ledger.json").exists()  # nothing was digested
    probe = InstanceLock(user)
    assert probe.acquire()  # and the lock is free again
    probe.release()


@pytest.mark.windows_only
def test_a_killed_recorder_leaves_no_stuck_lock_and_a_second_one_is_refused(tmp_path):
    user = tmp_path / "user"
    user.mkdir()
    (user / "dry.game").write_text("running")
    rec = _spawn_recorder(user)
    try:
        assert _wait_for(lambda: _status(user).get("state") == "recording", 30, 0.1)
        second = _spawn_recorder(user)
        assert second.wait(30) == 3  # one recorder per user folder
        probe = InstanceLock(user)
        assert not probe.acquire()  # the recorder holds the live lock while it records
        rec.kill()  # a crash (of the venv launcher: its job object takes the interpreter with it a moment later)
        rec.wait(10)
        assert _wait_for(probe.acquire, 10, 0.05)  # the operating system let go of it with the process
        probe.release()
        text, running = status_text(user)
        assert not running and "not running" in text
        # the session the crash cut off is not "being written" any more: the app's digest may take it
        from deadbymapper.learning.digest import being_written

        assert _sessions(user) and not any(being_written(s) for s in _sessions(user))
        # and a new recorder starts and records again (the pid in the status is the interpreter's)
        crashed = _status(user).get("pid")
        rec = _spawn_recorder(user)
        assert _wait_for(
            lambda: _status(user).get("state") == "recording" and _status(user).get("pid") != crashed, 30, 0.1
        )
        assert _stop(rec, user) == 0
    finally:
        if rec.poll() is None:
            rec.kill()
            rec.wait(5)


def test_a_pipeline_that_fails_to_start_frees_the_lock_and_is_not_retried_in_a_tight_loop(tmp_path):
    events: list[str] = []
    builds: list[int] = []

    def broken(_gate):
        builds.append(1)
        raise RuntimeError("no capture device")

    r = BackgroundRecorder(
        tmp_path,
        host_factory=broken,
        is_game_running=lambda: True,
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.01,
        poll_hold_s=0.01,
    )
    t = _start(r)
    try:
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "error")
        time.sleep(0.3)
        assert len(builds) == 1 and events == ["acquire", "release"] and not r.lock.held
    finally:
        r.request_stop()
        t.join(5)
    assert not t.is_alive()


# --------------------------------------------------------------------------- review 14 (PASS WITH FIXES)
def test_a_host_whose_start_fails_part_way_is_stopped_and_not_stacked(tmp_path):
    events: list[str] = []
    hosts: list[str] = []

    class HalfStarted(_Host):
        def start(self) -> None:
            hosts.append("started")
            self.events.append("start")
            raise RuntimeError("audio device vanished")  # sensors already running

    r = BackgroundRecorder(
        tmp_path,
        host_factory=lambda gate: HalfStarted(events, gate),
        is_game_running=lambda: True,
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.01,
        poll_hold_s=0.01,
    )
    t = _start(r)
    try:
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "error")
        assert _wait_for(lambda: "stop" in events)  # the half-started sensors are stopped
        assert events.index("release") < events.index("stop") or "release" in events
    finally:
        r.request_stop()
        t.join(5)
    assert hosts == ["started"]


def test_a_media_start_failure_rolls_the_session_recorder_back(monkeypatch):
    from deadbymapper.recording.media import MediaRecorder

    made = []
    real = learn_capture.SessionRecorder

    class Tracked(real):  # type: ignore[misc, valid-type]
        def __init__(self, *a, **k) -> None:
            super().__init__(*a, **k)
            made.append(self)

    monkeypatch.setattr(learn_capture, "SessionRecorder", Tracked)
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), recorder=True)
    gate = [False]
    app.record_gate = lambda: gate[0]
    app.start()
    try:
        gate[0] = True

        def broken(self) -> None:
            raise RuntimeError("no video writer")

        monkeypatch.setattr(MediaRecorder, "start", broken)
        with pytest.raises(RuntimeError):
            app.learning.start()
        assert app.recorder is None and app.media is None and not app.learning.owns_recorder
        assert made and made[-1]._f.closed
        assert all(getattr(h, "__self__", None) is not made[-1] for h in app.bus._handlers[None])  # detached
    finally:
        app.stop()


@pytest.mark.windows_only
def test_the_recorder_locks_fail_closed_and_access_denied_counts_as_held(tmp_path, monkeypatch):
    import deadbymapper.core.single_instance as si

    monkeypatch.setattr(si, "_create_mutex", lambda _name: (0, si.ERROR_ACCESS_DENIED))
    assert not si.InstanceLock(tmp_path).acquire()  # the app: an elevated copy holds it -> second launch
    assert not si.InstanceLock(tmp_path, fail_open=False).acquire()
    monkeypatch.setattr(si, "_create_mutex", lambda _name: (0, 87))  # any other failure of the lock itself
    assert si.InstanceLock(tmp_path).acquire()  # the app still starts (a guard never blocks the first copy)
    assert not si.InstanceLock(tmp_path, fail_open=False).acquire()  # the recorder does not
    monkeypatch.setattr(si, "_open_mutex", lambda _name: (0, si.ERROR_ACCESS_DENIED))
    assert si.mutex_exists("x")
    monkeypatch.setattr(si, "_open_mutex", lambda _name: (0, 2))
    assert not si.mutex_exists("x")
    r = BackgroundRecorder(tmp_path, host_factory=lambda g: None)  # type: ignore[arg-type, return-value]
    assert r.lock.fail_open is False


def test_the_recorder_never_writes_the_hud_calibration_and_gates_its_sessions(tmp_path, monkeypatch):
    from deadbymapper.background_recorder import AppHost
    from deadbymapper.capture.regions import CalibrationStore

    monkeypatch.setattr(CalibrationStore, "process_readonly", False, raising=False)  # restored after the test
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    gate = lambda: True  # noqa: E731
    host = AppHost(gate)
    assert host.app.record_gate is gate and host.app.recorder_mode
    store = CalibrationStore(tmp_path / "calibration" / "2560x1600_hud100.json")
    assert store.save_layout({"model": "box", "decided": True}) is False
    assert not (tmp_path / "calibration").exists()


def test_settings_are_read_only_a_broken_file_stays_and_record_sessions_is_off(monkeypatch):
    from deadbymapper.background_recorder import read_settings_readonly

    path = settings_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("{broken", encoding="utf-8")
    s = read_settings_readonly()
    assert path.read_text(encoding="utf-8") == "{broken" and not path.with_suffix(".bad.json").exists()
    assert s.record_sessions is False
    path.write_text('{"record_sessions": true, "learn": {"enabled": false, "auto_digest": true}}', encoding="utf-8")
    s = read_settings_readonly()
    assert s.record_sessions is False and s.learn.auto_digest is False


def test_the_recorders_video_gets_the_apps_name_mask(monkeypatch):
    monkeypatch.setattr(app_mod.App, "_build_live", _fake_live)
    app = App("live", Settings(), recorder=True)
    app.start()
    try:
        assert app.media is not None
        assert app.media.mask == learn_capture.stored_video_mask() and app.media.mask
        assert app.media.mask_for is not None and app.media.mask_for(1280, 800)  # 16:10: a mask too
    finally:
        app.stop()


def test_a_recordings_folder_over_budget_pauses_and_resumes_by_itself(tmp_path):
    events: list[str] = []
    big = tmp_path / "recordings" / "2026-12-15_200000" / "frames_000.mp4"
    big.parent.mkdir(parents=True)
    big.write_bytes(b"\0" * 20_000)
    r = BackgroundRecorder(
        tmp_path,
        host_factory=lambda gate: _Host(events, gate),
        is_game_running=lambda: True,
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.02,
        poll_hold_s=0.01,
        budget_gb=lambda: 10_000 / 1e9,  # the player's budget + 10 GB, scaled down
        budget_check_s=0.05,
    )
    t = _start(r)
    try:
        assert _wait_for(lambda: (read_recorder_status(tmp_path) or {}).get("state") == "paused_budget")
        doc = read_recorder_status(tmp_path)
        assert "GB" in doc["state_text"] and "app" in doc["state_text"] and not doc["holds_lock"]
        assert events == [] and big.exists()  # nothing recorded, nothing deleted
        big.unlink()  # the app pruned
        assert _wait_for(lambda: "session" in events)
    finally:
        r.request_stop()
        t.join(5)


def test_a_failing_game_check_is_unknown_and_does_not_end_the_recorder(tmp_path):
    events: list[str] = []
    calls = [0]

    def flaky() -> bool:
        calls[0] += 1
        if calls[0] <= 3:
            raise OSError("access denied while listing processes")
        return True

    r = BackgroundRecorder(
        tmp_path,
        host_factory=lambda gate: _Host(events, gate),
        is_game_running=flaky,
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.02,
        poll_hold_s=0.01,
        game_check_s=0.02,
    )
    t = _start(r)
    try:
        assert _wait_for(lambda: "session" in events)
        assert t.is_alive()
        calls[0] = -100  # it fails again while recording: unknown keeps the current state
        time.sleep(0.2)
        assert "closed" not in events and t.is_alive()
    finally:
        r.request_stop()
        t.join(5)


def test_no_recording_status_is_written_once_the_hand_over_has_begun(tmp_path):
    r = _runner(tmp_path, [], [False])
    r._set_state("handing_over", "app", force=True)
    r._closing = True
    r._set_state("recording", unless_closing=True)
    assert r.state == "handing_over" and read_recorder_status(tmp_path)["state"] == "handing_over"


def test_a_starting_recorder_retries_its_guard_for_a_moment():
    from deadbymapper.core.single_instance import acquire_retrying

    class Lock:
        def __init__(self, free_after: int) -> None:
            self.calls, self.free_after = 0, free_after

        def acquire(self) -> bool:
            self.calls += 1
            return self.calls > self.free_after

    assert acquire_retrying(Lock(3), timeout_s=1.0, poll_s=0.01)  # a --status probe held it for a moment
    assert not acquire_retrying(Lock(10**9), timeout_s=0.1, poll_s=0.01)  # a recorder really runs


def test_recording_without_a_picture_says_so_and_status_shows_what_was_recorded(tmp_path):
    events: list[str] = []

    class Blind(_Host):
        def info(self) -> dict:
            return {
                "session": "S1",
                "recorded_min": 0.0,
                "in_trial": False,
                "paused": "",
                "frames": 0,
                "key_events": 12,
                "sound_s": 30.5,
                "foreground": True,
            }

    r = BackgroundRecorder(
        tmp_path,
        host_factory=lambda gate: Blind(events, gate),
        is_game_running=lambda: True,
        lock=_Lock(events),  # type: ignore[arg-type]
        poll_idle_s=0.02,
        poll_hold_s=0.01,
        status_every_s=0.05,
        no_picture_s=0.2,
    )
    t = _start(r)
    try:
        assert _wait_for(lambda: "no picture" in ((read_recorder_status(tmp_path) or {}).get("detail") or ""), 5)
        text, _ = status_text(tmp_path, running=True)
        assert "no picture" in text and "0 frames" in text and "12 key events" in text and "30 s of sound" in text
    finally:
        r.request_stop()
        t.join(5)


def _ps1(*args: str, env_user: Path) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["DBM_USER_DIR"] = str(env_user)
    return subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(ROOT / "scripts" / "recorder.ps1"),
            *args,
        ],
        env=env,
        capture_output=True,
        check=False,
        text=True,
        timeout=120,
    )


@pytest.mark.windows_only
def test_recorder_ps1_runs_without_a_source_argument(tmp_path):
    """The way a person runs it. Windows PowerShell 5.1 leaves $PSScriptRoot empty in parameter defaults."""
    res = _ps1("status", "-RecorderDir", str(tmp_path / "DeadByMapperRecorder"), env_user=tmp_path)
    assert res.returncode == 0 and not res.stderr.strip(), res.stderr
    assert "not running" in res.stdout


@pytest.mark.windows_only
def test_recorder_ps1_refuses_a_wrong_folder_and_a_half_built_source(tmp_path):
    user = tmp_path / "user"
    user.mkdir()
    full = tmp_path / "full"
    (full / "_internal").mkdir(parents=True)
    (full / "DeadByMapper.exe").write_bytes(b"MZ not really")
    half = tmp_path / "half"
    half.mkdir()
    (half / "DeadByMapper.exe").write_bytes(b"MZ not really")
    # a folder whose last part is not DeadByMapperRecorder (it would be MIRRORED - emptied - by robocopy)
    wrong = tmp_path / "Documents"
    res = _ps1("install", "-Source", str(full), "-RecorderDir", str(wrong), "-NoStart", env_user=user)
    assert res.returncode != 0 and "DeadByMapperRecorder" in (res.stdout + res.stderr) and not wrong.exists()
    # the user folder itself
    res = _ps1("install", "-Source", str(full), "-RecorderDir", str(user), "-NoStart", env_user=user)
    assert res.returncode != 0 and not (user / "_internal").exists()
    # a half-built source (no _internal) and one whose exe does not answer --version
    target = tmp_path / "DeadByMapperRecorder"
    for src in (half, full):
        res = _ps1("install", "-Source", str(src), "-RecorderDir", str(target), "-NoStart", env_user=user)
        assert res.returncode != 0 and "build" in (res.stdout + res.stderr).lower()
        assert not target.exists() or not any(target.iterdir())
