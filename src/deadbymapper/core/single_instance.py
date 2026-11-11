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
"""

from __future__ import annotations

import contextlib
import hashlib
import sys
from pathlib import Path

SHOW_REQUEST = "show.request"
ERROR_ALREADY_EXISTS = 183
ASFW_ANY = 0xFFFFFFFF  # AllowSetForegroundWindow: whoever answers the request may come to the front


def needs_lock(run_mode: str) -> bool:
    """Live mode senses the game, records and learns; demo and replay do none of that."""
    return run_mode == "live"


def mutex_name(user_dir: Path) -> str:
    """Pure: the lock's name for a user folder (same folder, however it is spelled -> same name)."""
    key = str(Path(user_dir).resolve()).casefold().replace("\\", "/").rstrip("/")
    return "Local\\DeadByMapper-live-" + hashlib.sha1(key.encode("utf-8")).hexdigest()[:20]


class InstanceLock:
    """``acquire()`` -> False when another process (or another lock object) holds this user folder."""

    def __init__(self, user_dir: Path) -> None:
        self.name = mutex_name(user_dir)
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
        import ctypes  # pragma: no cover - exercised by the windows_only test
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CreateMutexW.restype = wintypes.HANDLE
        kernel32.CreateMutexW.argtypes = [ctypes.c_void_p, wintypes.BOOL, wintypes.LPCWSTR]
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        ctypes.set_last_error(0)
        handle = kernel32.CreateMutexW(None, False, self.name)
        err = ctypes.get_last_error()
        if not handle:
            # The lock itself failed (not "somebody has it"): start anyway - a guard against a second
            # copy must never be the reason the first one does not open.
            self._handle = -1
            return True
        if err == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            return False
        self._handle = int(handle)
        return True

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None or handle == -1 or sys.platform != "win32":
            return
        import ctypes  # pragma: no cover
        from ctypes import wintypes

        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle(handle)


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


def second_launch(
    user_dir: Path, lock: InstanceLock, *, timeout_s: float = ANSWER_TIMEOUT_S, poll_s: float = 0.1
) -> str:
    """What a launch does when the lock is taken. Returns

    * ``"shown"`` - the running copy took the request (its dashboard is coming to the front): exit;
    * ``"start"`` - the other copy was on its way out (the player closed it and clicked the shortcut
      again straight away) and has let go of the lock, which this launch now HOLDS: start normally;
    * ``"stuck"`` - the lock is still held and nobody answers (a hung copy, or a headless diagnostic
      run): the caller must say so - a launch that silently does nothing is a trap (review 5).
    """
    import time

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
    "Task Manager and start it again."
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
