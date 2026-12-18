"""A quit that never ends must leave evidence, and must end.

2026-12-17, the owner's PC: the app was closed with a changed route, the save was written - and then nothing: no line in
the app log, only the start line in ``faulthandler.log``, the window ended by Windows two minutes later as hung. (The
cause was a cancelled quit, ``tests/test_ui_quit.py``; this module is for the next one, whatever it is.)

``arm(why)`` at the moment a quit begins:
  * one line in this process's faulthandler log ("quit began: ...", with the pid);
  * ``faulthandler.dump_traceback_later``: if the process is still alive ``DUMP_AFTER_S`` later, the stacks of EVERY
    thread go into that log - written by faulthandler's own C thread, so a main thread stuck in native code with the
    interpreter lock held still leaves them;
  * a last bound: ``HARD_EXIT_S`` after the quit began the process ends itself (``os._exit``), after a second dump.
    Every wait of the teardown has its own, much shorter timeout (an open recording is finalised within seconds); a
    process still there after two minutes is stuck, holds the instance lock (the next start would report "stuck") and
    would only be ended by the player in the Task Manager.
``disarm()`` on a clean exit. Only a process ENTRY (``__main__``: the app, the recorder) calls ``enable()``: a test that
runs the real quit path in the test process is never dumped or ended. ``step(name, bound_s)`` times one teardown step
and says in the app log when it took longer than its bound - "which step ran out" is then one line, not a guess.

No Qt, no threads that touch anything but a file: safe from any thread, in the app, the recorder and tests."""

from __future__ import annotations

import contextlib
import faulthandler
import logging
import os
import sys
import threading
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import IO

log = logging.getLogger(__name__)

DUMP_AFTER_S = 20.0  # a normal quit takes 1-3 s (the recording is finalised within its own 5 s joins)
HARD_EXIT_S = 120.0  # still alive this long after the quit began: stuck - end the process
HARD_EXIT_CODE = 5


def log_name(argv: list[str] | None = None) -> str:
    """The faulthandler log of THIS process (the same names as ``packaging/launcher.py``)."""
    args = sys.argv if argv is None else argv
    if "--digest-worker" in args:
        return "faulthandler-digest.log"
    if "--recorder" in args:
        return "faulthandler-recorder.log"
    return "faulthandler.log"


class _Watch:
    def __init__(self) -> None:
        self.enabled = False
        self.lock = threading.Lock()
        self.file: IO[str] | None = None
        self.armed_at = 0.0
        self.why = ""
        self.cancel = threading.Event()
        self.thread: threading.Thread | None = None


_W = _Watch()


def enable(on: bool = True) -> None:
    """This process may arm the watch (its entry point says so; never a library, never a test process)."""
    _W.enabled = bool(on)


def is_armed() -> bool:
    return _W.file is not None


def _logs_dir() -> Path:
    from ..config.paths import logs_dir

    return logs_dir()


def arm(
    why: str,
    *,
    dump_after_s: float = DUMP_AFTER_S,
    hard_exit_s: float | None = HARD_EXIT_S,
    folder: Path | None = None,
    name: str | None = None,
) -> bool:
    """Start the watch (once per process: a second call while armed does nothing and returns False; without
    ``enable()`` nothing happens either)."""
    with _W.lock:
        if _W.file is not None or not _W.enabled:
            return False
        try:
            path = (folder or _logs_dir()) / (name or log_name())
            f = path.open("a", encoding="utf-8")
            f.write(
                f"--- {datetime.now().isoformat(timespec='seconds')} pid={os.getpid()} quit began: {why} "
                f"(stacks of every thread follow if it is still running after {dump_after_s:.0f} s)\n"
            )
            f.flush()
        except OSError:
            log.warning("quit watch: could not open the faulthandler log", exc_info=True)
            return False
        _W.file, _W.armed_at, _W.why = f, time.monotonic(), why
        _W.cancel = threading.Event()
        faulthandler.dump_traceback_later(dump_after_s, repeat=False, file=f, exit=False)
        if hard_exit_s is not None:
            _W.thread = threading.Thread(
                target=_last_bound, args=(f, _W.cancel, hard_exit_s), name="quit-watch", daemon=True
            )
            _W.thread.start()
    log.info("quit began: %s", why)
    return True


def _last_bound(f: IO[str], cancel: threading.Event, after_s: float) -> None:
    if cancel.wait(after_s):
        return
    with contextlib.suppress(Exception):
        log.error(
            "quit: still running %.0f s after the quit began - ending the process (stacks in %s)", after_s, f.name
        )
        f.write(f"--- pid={os.getpid()} still running {after_s:.0f} s after the quit began: ending the process\n")
        f.flush()
        faulthandler.dump_traceback(file=f, all_threads=True)
        f.flush()
        logging.shutdown()
    os._exit(HARD_EXIT_CODE)


def disarm() -> None:
    """A clean exit: no dump, no hard bound, the log handle closed."""
    with _W.lock:
        f, _W.file = _W.file, None
        if f is None:
            return
        _W.cancel.set()
        faulthandler.cancel_dump_traceback_later()
        took = time.monotonic() - _W.armed_at
    log.info("quit: done in %.1f s", took)
    with contextlib.suppress(OSError, ValueError):
        f.write(f"--- pid={os.getpid()} quit finished in {took:.1f} s\n")  # "began" without this line: it hung
        f.close()


@contextlib.contextmanager
def step(name: str, bound_s: float) -> Iterator[None]:
    """Time one teardown step; a step that took longer than ``bound_s`` is named in the app log (a wait that ran out of
    its own timeout shows up here with about that timeout)."""
    t0 = time.monotonic()
    try:
        yield
    finally:
        took = time.monotonic() - t0
        if took > bound_s:
            log.warning("quit: %s took %.1f s (more than %.1f s)", name, took, bound_s)
