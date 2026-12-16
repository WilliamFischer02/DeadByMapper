"""One LIVE DeadByMapper per user folder.

Two live copies answer the same in-game key, capture the same game and write the same settings and
knowledge files. On 2026-11-10 the owner started the app a second time while the first copy's dashboard
was hidden for a trial: every F7 press flipped BOTH minimaps, the two took turns at the same spot, and
one of them was always on screen - "a minimap is stuck open as an overlay on my game".

* The lock is a named mutex (Windows), keyed on the user folder: a throw-away ``DBM_USER_DIR`` (tests,
  the installer's warm-up, QA renders) never collides with the player's app. The operating system
  releases it when the process ends, however it ends - there is no stale lock file to clean up.
* Only live mode takes it (``needs_lock``). A demo or a replay senses nothing and may run next to it.
* A second launch does not start. It leaves ``show.request`` in the user folder and exits; the running
  copy answers by bringing its dashboard to the front (``ui/qt_app.py``), also in the middle of a trial,
  when the dashboard is otherwise hidden. Same mechanism as ``quit.request``: a local file in this
  user's own folder, nothing listens on a network.
* The background recorder (``--recorder``, ``background_recorder.py``) takes the SAME lock while it
  records, so it and the app are never live together. It never answers ``show.request`` the way the app
  does (it has no dashboard): it closes its session, lets go of the lock and LEAVES the file, so the
  launch that wrote it sees the lock come free and starts normally (``"start"``) - an app build that
  knows nothing of the recorder (only ``show.request``, 4 s) included. Its own files: ``RECORDER_STOP``
  (a clean exit on request) and ``RECORDER_STATUS`` (what it is doing, for the player and the app's log).
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

SHOW_REQUEST = "show.request"
RECORDER_STOP = "recorder.stop"  # created by scripts/recorder.ps1 stop: the recorder exits cleanly
RECORDER_STATUS = "recorder.status.json"  # rewritten by the recorder on every change and every few seconds
ERROR_ALREADY_EXISTS = 183
ERROR_ACCESS_DENIED = 5
ASFW_ANY = 0xFFFFFFFF  # AllowSetForegroundWindow: whoever answers the request may come to the front
SYNCHRONIZE = 0x00100000


def needs_lock(run_mode: str) -> bool:
    """Live mode senses the game, records and learns; demo and replay do none of that."""
    return run_mode == "live"


def mutex_name(user_dir: Path, kind: str = "live") -> str:
    """Pure: the lock's name for a user folder (same folder, however it is spelled -> same name).
    ``kind="recorder"`` names the guard that keeps a second background recorder from starting."""
    key = str(Path(user_dir).resolve()).casefold().replace("\\", "/").rstrip("/")
    return f"Local\\DeadByMapper-{kind}-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


def _kernel32():  # pragma: no cover - Windows only
    import ctypes
    from ctypes import wintypes

    k = ctypes.WinDLL("kernel32", use_last_error=True)
    k.CreateMutexW.restype = wintypes.HANDLE
    k.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
    k.OpenMutexW.restype = wintypes.HANDLE
    k.OpenMutexW.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.LPCWSTR]
    k.CloseHandle.argtypes = [wintypes.HANDLE]
    return k


def _create_mutex(name: str) -> tuple[int, int]:  # pragma: no cover - Windows only
    """(handle or 0, last error) of CreateMutexW - one seam for the tests."""
    import ctypes

    k = _kernel32()
    ctypes.set_last_error(0)
    handle = k.CreateMutexW(None, False, name)
    return int(handle or 0), ctypes.get_last_error()


def _open_mutex(name: str) -> tuple[int, int]:  # pragma: no cover - Windows only
    import ctypes

    k = _kernel32()
    ctypes.set_last_error(0)
    handle = k.OpenMutexW(SYNCHRONIZE, False, name)
    return int(handle or 0), ctypes.get_last_error()


def _close_handle(handle: int) -> None:  # pragma: no cover - Windows only
    _kernel32().CloseHandle(handle)


def mutex_exists(name: str) -> bool:
    """Is a mutex of this name held by anybody right now? Opens it without creating it. NOTE: for the
    moment the probe holds its handle, the mutex exists even if its owner has just let go - a process
    that starts in that instant finds it taken, so starters retry for about a second
    (``acquire_retrying``). ACCESS_DENIED (an elevated owner) counts as "exists". False off Windows."""
    if sys.platform != "win32":
        return False
    handle, err = _open_mutex(name)
    if not handle:
        return err == ERROR_ACCESS_DENIED
    _close_handle(handle)
    return True


class InstanceLock:
    """``acquire()`` -> False when another process (or another lock object) holds this user folder.

    ACCESS_DENIED from the operating system means a copy running with other rights (elevated) holds it:
    that is "held" for everybody. Any other failure of the lock itself: the app starts anyway
    (``fail_open``, a guard must never be the reason the first copy does not open); the background
    recorder (``fail_open=False``) does not - for it, "not sure" means "not mine"."""

    def __init__(self, user_dir: Path, kind: str = "live", *, fail_open: bool = True) -> None:
        self.name = mutex_name(user_dir, kind)
        self.fail_open = fail_open
        self._handle: int | None = None

    @property
    def held(self) -> bool:
        return self._handle is not None

    def acquire(self) -> bool:
        if self._handle is not None:
            return True
        if sys.platform != "win32":
            self._handle = -1  # no lock off Windows: the app only senses anything on Windows
            return True
        handle, err = _create_mutex(self.name)
        if not handle:
            if err == ERROR_ACCESS_DENIED or not self.fail_open:
                return False
            self._handle = -1
            return True
        if err == ERROR_ALREADY_EXISTS:
            _close_handle(handle)
            return False
        self._handle = handle
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None or handle == -1 or sys.platform != "win32":
            return
        _close_handle(handle)


def acquire_retrying(lock: InstanceLock, *, timeout_s: float = 1.0, poll_s: float = 0.1) -> bool:
    """``lock.acquire()``, tried again for ``timeout_s``: a ``mutex_exists`` probe (``--status``, the app's
    log line) keeps a just-released mutex alive for an instant."""
    end = time.monotonic() + timeout_s
    while True:
        if lock.acquire():
            return True
        if time.monotonic() >= end:
            return False
        time.sleep(poll_s)


def request_show(user_dir: Path) -> Path:
    """Ask the running copy to bring its dashboard to the front. The launch the player just made owns
    the foreground, so it hands that right on - otherwise Windows would only flash the taskbar button."""
    if sys.platform == "win32":
        with contextlib.suppress(Exception):  # pragma: no cover
            import ctypes

            ctypes.windll.user32.AllowSetForegroundWindow(ASFW_ANY)
    path = Path(user_dir) / SHOW_REQUEST
    with contextlib.suppress(OSError):  # a folder that cannot be written must not crash the launch
        path.write_text("show\n", encoding="utf-8")
    return path


ANSWER_TIMEOUT_S = 4.0  # the running copy looks for the request once a second
# The background recorder lets go within about a second (it only has to close its files); this much is
# allowed when its status file says it holds the lock, so a slow disk never ends in "not answering".
RECORDER_HANDOVER_TIMEOUT_S = 15.0
RECORDER_STATUS_FRESH_S = 30.0  # the recorder rewrites its status every few seconds; older = it is gone


def read_recorder_status(user_dir: Path) -> dict[str, Any] | None:
    """The background recorder's last word (``RECORDER_STATUS``), or None. Never raises."""
    try:
        doc = json.loads((Path(user_dir) / RECORDER_STATUS).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def recorder_holds_lock(user_dir: Path, *, now: float | None = None) -> bool:
    """Does the background recorder say - recently - that it holds the live lock (it is recording)?"""
    doc = read_recorder_status(user_dir)
    if not doc or not doc.get("holds_lock"):
        return False
    try:
        age = (time.time() if now is None else now) - float(doc.get("updated_unix", 0.0))
    except (TypeError, ValueError):
        return False
    # a little in the future is fresh too: the recorder rounds the time it writes (and clocks are adjusted)
    return -2.0 <= age <= RECORDER_STATUS_FRESH_S


def second_launch(user_dir: Path, lock: InstanceLock, *, timeout_s: float | None = None, poll_s: float = 0.1) -> str:
    """What a launch does when the lock is taken. Returns

    * ``"shown"`` - the running copy took the request (its dashboard is coming to the front): exit;
    * ``"start"`` - the other copy was on its way out (the player closed it and clicked the shortcut
      again straight away, or it is the background recorder, which hands over) and has let go of the
      lock, which this launch now HOLDS: start normally;
    * ``"stuck"`` - the lock is still held and nobody answers (a hung copy, or a headless diagnostic
      run): the caller must say so - a launch that silently does nothing is a trap (review 5).
    """
    if timeout_s is None:
        timeout_s = RECORDER_HANDOVER_TIMEOUT_S if recorder_holds_lock(user_dir) else ANSWER_TIMEOUT_S
    path = request_show(user_dir)
    end = time.monotonic() + timeout_s
    while True:
        if not path.exists():
            return "shown"
        if lock.acquire():
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)
            return "start"
        if time.monotonic() >= end:
            with contextlib.suppress(OSError):
                path.unlink(missing_ok=True)  # a copy that wakes up later must not pop up unasked
            return "stuck"
        time.sleep(poll_s)


STUCK_TEXT = (
    "DeadByMapper is already running, but it is not answering.\n\n"
    'If nothing of it is visible (or its minimap is stuck on screen), end "DeadByMapper" in the '
    'Task Manager and start it again. (The background recorder is "DeadByMapperRecorder": '
    "stop that one with scripts\\recorder.ps1 stop.)"
)


def tell_stuck() -> None:
    """Say that the running copy does not answer: a message box from the windowed exe (it has no
    console), a line on stderr otherwise (a dialog would block a terminal or a test run)."""
    if sys.platform == "win32" and getattr(sys, "frozen", False):  # pragma: no cover - needs the exe
        with contextlib.suppress(Exception):
            import ctypes

            ctypes.windll.user32.MessageBoxW(None, STUCK_TEXT, "DeadByMapper", 0x40)  # MB_ICONINFORMATION
            return
    if sys.stderr is not None:
        print(STUCK_TEXT, file=sys.stderr)
