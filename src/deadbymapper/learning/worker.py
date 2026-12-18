"""The digest in a PROCESS of its own.

Why not a thread: the digest is minutes of Python and numpy, and a thread shares the interpreter lock
with the live pipeline. Measured on 2026-11-10 in the installed app: one aggregate that takes 75 s on
its own took 40 MINUTES next to the live threads, and while it ran the screen capture fell from 30 to
3 frames a second - through three trials. "Yield at checkpoints" cannot fix that: the slower the work
gets, the longer it is until the next checkpoint.

So the app (``LearnService`` with ``isolate=True``) starts this module as a child process - the same
executable with ``--digest-worker`` first on the command line - once per session to digest:

* idle priority: it only gets processor time nobody else wants;
* it PAUSES while a trial is loading or running (the app holds a flag file up; every checkpoint and
  every ``breathe()`` waits on it) and carries on afterwards - nothing is thrown away;
* it stops for good when the app says so (stop flag) or is gone: the app holds one end of a pipe
  (the worker's standard input) and never writes to it; when the app ends, however it ends, that end
  closes and the worker's read returns. No process is ever opened or queried for this;
* it reports through a small result file; knowledge and ledger are the shared folder (atomic writes).

The worker only reads recordings and writes knowledge. It opens no window, starts no sensor and never
looks at the game.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import logging.handlers
import os
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import Any

from ..recording.events_file import has_events

WORKER_FLAG = "--digest-worker"
PAUSE_FLAG = "digest.pause"
STOP_FLAG = "digest.stop"
RESULT_FILE = "digest.result.json"
POLL_S = 0.2  # how often the flags are looked at, at most
ORPHAN_GRACE_S = 5.0  # the app is gone: this long to reach a checkpoint and leave tidily, then exit anyway

log = logging.getLogger(__name__)


RUNNING_FILE = "digest.running"  # locked by the worker for as long as it digests: the OS frees it when the process ends


@contextlib.contextmanager
def holding_running(control: Path) -> Iterator[None]:
    """Hold ``digest.running`` locked while a digest runs (``digest_running`` asks). A lock, not a file that says so: a
    worker that is ended leaves no stale "running" behind - the system releases the lock with the process."""
    control.mkdir(parents=True, exist_ok=True)
    try:
        fh = open(control / RUNNING_FILE, "a+b")  # noqa: SIM115 - held for the whole digest
    except OSError:
        yield  # cannot be marked: nothing that asks will wait for it, the digest itself still runs
        return
    try:
        if not _lock(fh):
            log.warning("another digest holds %s", control / RUNNING_FILE)
        yield
    finally:
        fh.close()  # releases the lock


def digest_running(control: Path) -> bool:
    """Does a digest worker run against this control folder right now (it holds the lock of ``holding_running``)?"""
    path = control / RUNNING_FILE
    if not path.exists():
        return False
    try:
        with open(path, "a+b") as fh:
            if not _lock(fh):
                return True
            _unlock(fh)
            return False
    except OSError:
        return True  # cannot even open it: assume the worst


def _lock(fh: Any) -> bool:
    fh.seek(0)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        return False
    return True


def _unlock(fh: Any) -> None:
    fh.seek(0)
    with contextlib.suppress(OSError):
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def control_dir() -> Path:
    """Where the app and its worker leave each other notes (flags, the result)."""
    from ..config.paths import user_dir

    p = user_dir() / "run"
    p.mkdir(parents=True, exist_ok=True)
    return p


# --------------------------------------------------------------------------- the parent's side
def worker_command(args: list[str]) -> list[str]:
    """This program again, as a digest worker (frozen exe or ``python -m deadbymapper``)."""
    if getattr(sys, "frozen", False):
        return [sys.executable, WORKER_FLAG, *args]
    return [sys.executable, "-m", "deadbymapper", WORKER_FLAG, *args]


def spawn(args: list[str]) -> subprocess.Popen[bytes]:
    """Start a worker: no window, idle priority, at most two maths threads. Its standard input is a
    pipe whose other end stays with us for as long as we live (``--watch-app``): never write to it."""
    flags = 0
    if sys.platform == "win32":
        flags = subprocess.IDLE_PRIORITY_CLASS | subprocess.CREATE_NO_WINDOW
    env = dict(os.environ)
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        env[var] = "2"
    return subprocess.Popen(  # our own executable with our own arguments
        worker_command([*args, "--watch-app"]),
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=flags,
        env=env,
    )


def set_flag(control: Path, name: str, on: bool) -> None:
    path = control / name
    with contextlib.suppress(OSError):
        if on:
            path.touch()
        else:
            path.unlink(missing_ok=True)


def read_result(control: Path) -> dict[str, Any] | None:
    try:
        data = json.loads((control / RESULT_FILE).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


# --------------------------------------------------------------------------- the worker's side
class Gate:
    """What the worker asks before and during every piece of work: may I go on, must I stop?"""

    def __init__(self, control: Path, orphaned: threading.Event | None = None, poll_s: float = POLL_S) -> None:
        self.control = control
        self.poll_s = poll_s
        self._orphaned = orphaned  # set when the app that started us is gone (watch_app)
        self._checked = -1e9
        self._stop = False
        self._pause = False

    def _look(self) -> None:
        now = time.monotonic()
        if now - self._checked < self.poll_s:
            return
        self._checked = now
        gone = self._orphaned is not None and self._orphaned.is_set()
        self._stop = self._stop or gone or (self.control / STOP_FLAG).exists()
        self._pause = (self.control / PAUSE_FLAG).exists()

    def stop(self) -> bool:
        self._look()
        return self._stop

    def wait(self) -> None:
        """Returns at once when the game does not need the machine; otherwise sleeps until it no longer
        does (or the app closes)."""
        self._look()
        while self._pause and not self._stop:
            time.sleep(self.poll_s)
            self._look()


def _app_end_closed() -> bool | None:
    """Block until the app's end of our standard-input pipe closes. True: it closed (the app is gone).
    None: there is nothing to watch (no pipe) - the stop flag is then the only signal."""
    # A raw read of descriptor 0, never ``sys.stdin``: a daemon thread blocked inside the buffered object
    # holds its lock, and the interpreter dies at exit trying to take it (seen as an access violation).
    try:
        while os.read(0, 1):  # the app never writes; b"" = its end is closed
            pass
        return True
    except BrokenPipeError:
        return True
    except OSError:
        pass  # no usable descriptor 0 (a windowed build): try the inherited handle itself
    if sys.platform != "win32":
        return None
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetStdHandle.restype = wintypes.HANDLE
    k32.GetStdHandle.argtypes = [wintypes.DWORD]
    k32.ReadFile.restype = wintypes.BOOL
    k32.ReadFile.argtypes = [
        wintypes.HANDLE,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.POINTER(wintypes.DWORD),
        ctypes.c_void_p,
    ]
    handle = k32.GetStdHandle(0xFFFFFFF6)  # STD_INPUT_HANDLE
    if not handle or handle == wintypes.HANDLE(-1).value:
        return None
    buf = ctypes.create_string_buffer(1)
    got = wintypes.DWORD(0)
    while True:
        if not k32.ReadFile(handle, buf, 1, ctypes.byref(got), None):
            return True if ctypes.get_last_error() == 109 else None  # ERROR_BROKEN_PIPE: closed
        if got.value == 0:
            return True


def watch_app(orphaned: threading.Event, grace_s: float = ORPHAN_GRACE_S) -> None:
    """Thread body: when the app is gone, say so - and if the digest does not reach a checkpoint within
    ``grace_s``, end the process (an app that crashed must not leave a worker computing for minutes;
    every document is replaced as a whole and the ledger is written per learner, so nothing breaks)."""
    if _app_end_closed() is not True:
        return
    orphaned.set()
    time.sleep(grace_s)
    log.warning("digest worker %d: the app is gone, ending", os.getpid())
    logging.shutdown()
    os._exit(3)


def _lower_priority() -> None:
    """Idle priority, whoever started us (the app does it too, at creation)."""
    if sys.platform != "win32":
        return
    with contextlib.suppress(Exception):
        import ctypes

        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000040)  # IDLE_PRIORITY_CLASS


def _setup_logging() -> None:
    """A log file of its own: two processes cannot rotate one file on Windows."""
    from ..config.paths import logs_dir

    handlers: list[logging.Handler] = []
    with contextlib.suppress(OSError):
        handlers.append(
            logging.handlers.RotatingFileHandler(
                logs_dir() / "digest.log", maxBytes=1_000_000, backupCount=2, encoding="utf-8"
            )
        )
    if sys.stderr:
        handlers.append(logging.StreamHandler(sys.stderr))
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", handlers=handlers
    )


def _write_result(control: Path, data: dict[str, Any]) -> None:
    tmp = control / f"{RESULT_FILE}.{os.getpid()}.tmp"
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        tmp.replace(control / RESULT_FILE)
    except OSError:
        log.exception("could not write the digest result")


def worker_main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(prog="deadbymapper --digest-worker", description=__doc__.split("\n", 1)[0])
    what = ap.add_mutually_exclusive_group(required=True)
    what.add_argument("--session", type=Path, help="digest this recorded session")
    what.add_argument("--aggregates", action="store_true", help="rebuild the sections an earlier digest left owing")
    ap.add_argument(
        "--defer-heavy",
        action="store_true",
        help="more sessions are queued: heavy sections stay owed and are rebuilt once the queue is empty",
    )
    ap.add_argument("--knowledge", type=Path, default=None, help="knowledge folder (default: the user's)")
    ap.add_argument("--control", type=Path, default=None, help="folder with the pause / stop flags and the result")
    ap.add_argument("--token", default="", help="copied into the result: whose result it is")
    ap.add_argument(
        "--watch-app",
        action="store_true",
        help="standard input is a pipe held by the app: stop when its other end closes (the app is gone)",
    )
    args = ap.parse_args(argv)

    _lower_priority()
    _setup_logging()
    control = args.control or control_dir()
    orphaned = threading.Event()
    if args.watch_app:
        threading.Thread(target=watch_app, args=(orphaned,), name="watch-app", daemon=True).start()
    gate = Gate(control, orphaned)
    with contextlib.suppress(Exception):
        import cv2

        cv2.setNumThreads(1)
    from .store import KnowledgeStore

    store = KnowledgeStore(args.knowledge)
    name = args.session.name if args.session else "owed aggregates"
    log.info("digest worker %d: %s", os.getpid(), name)
    try:
        with holding_running(control):
            report = _run(args, store, gate)
    except Exception as exc:  # reported, never a dialog over the game
        log.exception("digest worker failed on %s", name)
        _write_result(control, {"session": name, "token": args.token, "crashed": f"{type(exc).__name__}: {exc}"})
        return 1
    log.info(
        "digest worker %d done: %s in %.0f s (extracted %s, skipped %s, errors %s)",
        os.getpid(),
        name,
        report.seconds,
        report.extracted,
        report.skipped,
        report.errors,
    )
    _write_result(control, {**asdict(report), "token": args.token})
    return 0


def _run(args: argparse.Namespace, store: Any, gate: Gate) -> Any:
    from . import digest as dg

    if not args.session:
        return dg.finish_aggregates(store, should_stop=gate.stop, wait=gate.wait)
    if not has_events(args.session):
        raise FileNotFoundError(f"not a recorded session: {args.session}")
    return dg.digest_session(args.session, store, should_stop=gate.stop, wait=gate.wait, defer_heavy=args.defer_heavy)
