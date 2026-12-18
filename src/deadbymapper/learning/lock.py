"""One lock for everything that writes evidence or sections from outside the live app's own small writes.

``run/digest.running`` (in the worker's control folder) is LOCKED - not merely present - by whoever digests or forgets:
the digest worker for its whole run, ``tools/learn.py digest`` / ``rebuild`` in-process, and ``digest.forget_session``
for its whole run. Holding the lock IS the check: nobody asks "is somebody there?" and then acts on a stale answer.
The system releases the lock with the process, so a worker or a forget that is ended leaves no stale "running".

A worker that finds it held waits ``LOCK_WAIT_S`` (a probe holds it for an instant) and then reports ``busy``: no
digest, nothing noted; the app's learning service tries again at its next poll and never counts that as a failure.
"""

from __future__ import annotations

import contextlib
import logging
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

RUNNING_FILE = "digest.running"
LOCK_WAIT_S = 1.0  # a worker that finds the lock held tries this long (a probe takes it for an instant)

log = logging.getLogger(__name__)


@contextlib.contextmanager
def knowledge_lock(control: Path, wait_s: float = 0.0) -> Iterator[bool]:
    """Take and hold ``digest.running`` for the length of the ``with``; yields whether it was got. Fails CLOSED: a lock
    file that cannot even be opened yields False (the caller then does not digest / forget)."""
    try:
        control.mkdir(parents=True, exist_ok=True)
        fh = open(control / RUNNING_FILE, "a+b")  # noqa: SIM115 - held for the whole ``with``
    except OSError:
        log.warning("cannot open %s", control / RUNNING_FILE, exc_info=True)
        yield False
        return
    got = False
    try:
        deadline = time.monotonic() + wait_s
        got = _lock(fh)
        while not got and time.monotonic() < deadline:
            time.sleep(0.05)
            got = _lock(fh)
        yield got
    finally:
        if got:
            _unlock(fh)
        fh.close()


def digest_running(control: Path) -> bool:
    """Does somebody hold the lock right now? For a display only (``tools/learn.py status``, tests): acting on this
    answer is a race - take ``knowledge_lock`` instead."""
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
