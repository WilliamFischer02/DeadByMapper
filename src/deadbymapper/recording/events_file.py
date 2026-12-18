"""A session's events file, plain (``events.jsonl``, as the recorder writes it) or compressed (``events.jsonl.gz``).

Every reader goes through ``open_events`` / ``events_file`` / ``has_events``: they take whichever form is there, the
plain one first. Only a session that is finished with (its media pruned, nothing left to digest, nobody writing it) is
compressed (``learning/digest.py`` ``compress_pruned_events``): 14 MB a match -> about 1.2 MB, measured.

``compress_events`` can be ENDED at any line (the app closes or crashes) without losing or doubling a session's events:

    1. the plain file is read once: its bytes are hashed, its lines counted, and written to ``events.jsonl.gz.tmp``
    2. the temporary file is flushed to the disk and read back: same hash, same line count, or it is deleted
    3. it is put in place as ``events.jsonl.gz`` (nothing had that name: readers still take the plain file)
    4. only then the plain file goes; a reader that holds it open (Windows refuses the delete) keeps it for now,
       and both stay, the same events twice on disk but once to every reader

A leftover is recognised on the next pass (``tidy``): a temporary file is deleted; plain AND compressed = a pass that
ended between 3 and 4: the compressed file is checked against the plain one once more, then the plain one goes (or, if
they differ, the compressed one).
"""

from __future__ import annotations

import contextlib
import gzip
import hashlib
import io
import logging
import os
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import IO, Literal

log = logging.getLogger(__name__)

PLAIN = "events.jsonl"
COMPRESSED = "events.jsonl.gz"
TEMP = COMPRESSED + ".tmp"
GZIP_LEVEL = 6  # chosen on the owner's sessions (docs/research/2026-12-17/core.md)
_CHUNK = 1 << 20


def events_file(session_dir: Path) -> Path | None:
    """The file a reader should open: the plain one while it exists, else the compressed one, else None."""
    plain = session_dir / PLAIN
    if plain.exists():
        return plain
    packed = session_dir / COMPRESSED
    return packed if packed.exists() else None


def has_events(session_dir: Path) -> bool:
    """A recorded session (its events in either form)."""
    return events_file(session_dir) is not None


def is_compressed(session_dir: Path) -> bool:
    return not (session_dir / PLAIN).exists() and (session_dir / COMPRESSED).exists()


def open_events(session_dir: Path, mode: Literal["t", "b"] = "t", *, errors: str = "strict") -> IO[str] | IO[bytes]:
    """Open the session's events for reading, line by line, in text (UTF-8, universal newlines) or binary mode,
    whichever form is on disk. Raises FileNotFoundError when there is neither."""
    plain = session_dir / PLAIN
    if plain.exists():
        try:
            if mode == "b":
                return plain.open("rb")
            return plain.open("r", encoding="utf-8", errors=errors)
        except FileNotFoundError:
            pass  # compressed between the look and the open: the compressed file is complete by then
    packed = session_dir / COMPRESSED
    if not packed.exists():
        raise FileNotFoundError(plain)
    raw = gzip.open(packed, "rb")  # noqa: SIM115 - handed to the caller (buffered: lines as fast as from a plain file)
    if mode == "b":
        return raw  # type: ignore[return-value]
    return io.TextIOWrapper(raw, encoding="utf-8", errors=errors)  # type: ignore[arg-type]


@dataclass(frozen=True, slots=True)
class Digest:
    sha256: str
    lines: int
    size: int


def _digest_stream(f: IO[bytes], sink: Callable[[bytes], object] | None = None) -> Digest:
    h = hashlib.sha256()
    lines = size = 0
    last = b"\n"
    while chunk := f.read(_CHUNK):
        h.update(chunk)
        lines += chunk.count(b"\n")
        size += len(chunk)
        last = chunk[-1:]
        if sink is not None:
            sink(chunk)
    if last != b"\n":
        lines += 1  # a last line without its newline (a session ended by a crash) is a line too
    return Digest(h.hexdigest(), lines, size)


def digest_of(path: Path) -> Digest:
    """Hash, line count and size of the events' CONTENT (a compressed file is read decompressed)."""
    opener = gzip.open if path.name.endswith(".gz") or path.name.endswith(".gz.tmp") else open
    with opener(path, "rb") as f:  # type: ignore[operator]
        return _digest_stream(f)


@dataclass(frozen=True, slots=True)
class Compressed:
    session: str
    done: bool  # the session's events are compressed now
    why: str = ""  # when not: "busy" (somebody holds the plain file), "no events", "mismatch"
    before: int = 0  # bytes
    after: int = 0
    lines: int = 0


def tidy(session_dir: Path) -> str:
    """Clean what an ended pass left: returns "" (nothing / cleaned), or "busy" (a file could not be removed yet)."""
    tmp = session_dir / TEMP
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        return "busy"
    plain, packed = session_dir / PLAIN, session_dir / COMPRESSED
    if not (plain.exists() and packed.exists()):
        return ""
    # ended between "put in place" and "plain removed" (or the plain file was held open then)
    try:
        same = digest_of(plain) == digest_of(packed)
    except (OSError, EOFError, gzip.BadGzipFile):
        same = False
    try:
        if same:
            plain.unlink()
        else:
            log.warning("%s: compressed events differ from the plain ones - the compressed copy goes", session_dir.name)
            packed.unlink()
    except OSError:
        return "busy"
    return ""


def compress_events(
    session_dir: Path,
    *,
    level: int = GZIP_LEVEL,
    _step: Callable[[str], None] | None = None,
) -> Compressed:
    """Replace the session's plain events file by a gzip file with the same content (see the module text for the order
    of writes). The caller decides WHETHER (a finished session, see ``digest.compress_pruned_events``). ``_step`` is
    called at every step with its name (tests end the process there)."""
    step = _step or (lambda _name: None)
    sid = session_dir.name
    if tidy(session_dir) == "busy":
        return Compressed(sid, False, "busy")
    plain, packed, tmp = session_dir / PLAIN, session_dir / COMPRESSED, session_dir / TEMP
    if not plain.exists():
        return Compressed(sid, packed.exists(), "" if packed.exists() else "no events")
    try:
        before = plain.stat()
        step("read")
        with plain.open("rb") as src, open(tmp, "wb") as raw:
            # mtime 0 and no file name in the header: the same events always give the same bytes
            with gzip.GzipFile(filename="", mode="wb", compresslevel=level, fileobj=raw, mtime=0) as gz:
                want = _digest_stream(src, gz.write)
            raw.flush()
            os.fsync(raw.fileno())  # on the disk BEFORE it may replace anything
        step("written")
        got = digest_of(tmp)
        if got != want:
            tmp.unlink(missing_ok=True)
            log.error("%s: the compressed events did not read back the same - left plain", sid)
            return Compressed(sid, False, "mismatch")
        step("verified")
        now = plain.stat()
        if (now.st_size, now.st_mtime_ns) != (before.st_size, before.st_mtime_ns):
            tmp.unlink(missing_ok=True)
            return Compressed(sid, False, "busy")  # written to meanwhile: not a finished session after all
        os.replace(tmp, packed)
        step("in place")
        after = packed.stat().st_size
    except OSError:
        log.info("%s: events not compressed this time", sid, exc_info=True)
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        return Compressed(sid, False, "busy")
    try:
        plain.unlink()
    except OSError:  # a reader holds it (Windows): both stay, readers keep the plain one; finished next time
        log.info("%s: plain events still in use - removed next time", sid)
        return Compressed(sid, False, "busy", before.st_size, after, want.lines)
    step("done")
    return Compressed(sid, True, "", before.st_size, after, want.lines)
