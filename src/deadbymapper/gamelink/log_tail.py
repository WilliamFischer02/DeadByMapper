"""Tails DeadByDaylight.log (shared read; the game keeps writing it).

Handles: file not existing yet, the game recreating it on launch (new file identity or size
shrink), UTF-8 or UTF-16 encodings (BOM-detected), partial last lines.

Current builds of the game ENCRYPT this file (measured 2026-11-09 on 10.2.2: 8.0 bits/byte from the
first byte, no text). That is BHVR's deliberate protection and we do not try to undo it
(docs/FAIR_PLAY.md): a file that is not text is detected when it is (re)opened, no line is ever
published from it, and the service reports "disabled". Map and trial state come from the screen.
"""

from __future__ import annotations

import codecs
import logging
import math
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path

from ..config.paths import dbd_log_file
from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.events import LogLine
from ..core.lifecycle import ThreadedService
from . import game_config

log = logging.getLogger(__name__)


def _detect_encoding(head: bytes) -> tuple[str, int]:
    if head.startswith(codecs.BOM_UTF16_LE):
        return "utf-16-le", 2
    if head.startswith(codecs.BOM_UTF16_BE):
        return "utf-16-be", 2
    if head.startswith(codecs.BOM_UTF8):
        return "utf-8", 3
    return "utf-8", 0


SNIFF_BYTES = 4096
GARBAGE_LIMIT = 0.05  # share of undecodable / control characters above which a file is not a text log
EXOTIC_LIMIT = 0.30  # share of characters beyond Latin Extended above which it is not an engine log


def _text_ok(text: str) -> bool:
    """True if already-decoded ``text`` is ordinary text (few undecodable / control characters)."""
    if not text:
        return True
    bad = sum(1 for ch in text if ch == "\ufffd" or (ord(ch) < 32 and ch not in "\t\r\n"))
    if bad / len(text) > GARBAGE_LIMIT:
        return False
    # An engine log is overwhelmingly Latin text. Random bytes read as UTF-16 are valid code points
    # from all over Unicode - too short for an entropy estimate, but unmistakable by where they land.
    exotic = sum(1 for ch in text if ord(ch) > 0x24F)
    return exotic / len(text) <= EXOTIC_LIMIT


ENTROPY_LIMIT_BITS = 7.0  # bits per byte; text logs sit near 3-5, ciphertext at 8
ENTROPY_MIN_BYTES = 256  # below this the estimate is meaningless


def _bytes_ok(data: bytes) -> bool:
    """Encoding-independent check on the RAW bytes: high byte entropy is not a text log, whatever a
    decoder makes of it (random bytes after a UTF-16 BOM decode to mostly valid code points)."""
    sample = data[:SNIFF_BYTES]
    if len(sample) < ENTROPY_MIN_BYTES:
        return True
    n = len(sample)
    entropy = -sum(c / n * math.log2(c / n) for c in Counter(sample).values())
    return entropy < ENTROPY_LIMIT_BITS


def looks_like_text(head: bytes, encoding: str = "utf-8") -> bool:
    """True if ``head`` is ordinary text: low byte entropy AND it decodes cleanly. Empty input is
    vacuously text: callers that must not trust an empty FILE (``LogTailer``) treat that case as
    undecided themselves."""
    if not head:
        return True
    return _bytes_ok(head) and _text_ok(head.decode(encoding, errors="replace"))


def _identity(st: os.stat_result) -> tuple[int, int, float]:
    # Windows: st_ctime is the CREATION time (changes when the game recreates the log).
    # POSIX: st_ctime changes on every write, so rely on device/inode only.
    return (st.st_dev, st.st_ino, st.st_ctime if os.name == "nt" else 0.0)


class LogTailer:
    """Pure tailing logic (no threads) - unit-testable."""

    def __init__(self, path: Path, *, start_at_end: bool = True, max_read: int = 4 << 20) -> None:
        self.path = path
        self.start_at_end = start_at_end
        self.max_read = max_read
        self._pos = 0
        self._ident: tuple[int, int, float] | None = None
        self._decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
        self._partial = ""
        self.rotations = 0
        # True: text, lines are read. False: not text (encrypted) - nothing is ever read from it.
        # None: undecided - the file is still empty (the game has just created it); nothing is read
        # until its first bytes can be judged. An empty file must never count as "text": the game
        # creates the log before writing, and whatever follows may be ciphertext.
        self.readable: bool | None = None

    def _sniff(self) -> tuple[str, int]:
        """Judge the head of the current file; sets ``readable`` (None while the file is empty)."""
        head = game_config.read_bytes_shared(self.path, 0, SNIFF_BYTES)  # shared read, handle held for it only
        encoding, bom = _detect_encoding(head[:4])
        usable = len(head) - bom - ((len(head) - bom) % 2 if encoding.startswith("utf-16") else 0)
        body = head[bom : bom + usable]
        self.readable = looks_like_text(body, encoding) if body else None
        return encoding, bom

    def _reset(self, st: os.stat_result, *, first: bool) -> None:
        encoding, bom = self._sniff()
        self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
        self._partial = ""
        self._ident = _identity(st)
        if first and self.start_at_end:
            pos = st.st_size
            if encoding.startswith("utf-16") and (pos - bom) % 2:
                pos -= 1
            self._pos = max(pos, bom)
        else:
            self._pos = bom

    def poll(self) -> list[str]:
        try:
            st = os.stat(self.path)
        except FileNotFoundError:
            return []
        if self._ident is None:
            self._reset(st, first=True)
        elif _identity(st) != self._ident or st.st_size < self._pos:
            self.rotations += 1
            log.info("log file rotated/recreated - reading new file from the top")
            self._reset(st, first=False)
        if self.readable is None and st.st_size > 0:
            # The file was empty when it was (re)opened and now has content: judge it before reading.
            encoding, bom = self._sniff()
            self._decoder = codecs.getincrementaldecoder(encoding)(errors="replace")
            self._partial = ""
            self._pos = max(self._pos, bom)
        if self.readable is None:
            return []  # still empty: nothing to judge, nothing to read
        if not self.readable:
            self._pos = st.st_size  # keep following the size so a recreated (maybe readable) file is noticed
            return []
        if st.st_size <= self._pos:
            return []
        # shared read (read / write / DELETE: the game may rename or delete its log mid-read), held for this read only
        data = game_config.read_bytes_shared(self.path, self._pos, min(st.st_size - self._pos, self.max_read))
        self._pos += len(data)
        fresh = self._decoder.decode(data)
        if not (_bytes_ok(data) and _text_ok(fresh)):
            # Second line of defence: a file that started as text (or slipped past the head check)
            # turned into something else. Drop the chunk unpublished and stop reading this file.
            self.readable = False
            self._partial = ""
            self._pos = st.st_size
            return []
        text = self._partial + fresh
        lines = text.split("\n")
        self._partial = lines.pop()  # incomplete last line (no newline yet)
        return [ln.rstrip("\r") for ln in lines if ln.strip()]


class LogTailService(ThreadedService):
    name = "gamelink.log"
    interval_s = 0.25

    def __init__(
        self, bus: EventBus, clock: Clock, path: Path | None = None, on_line: Callable[[str], None] | None = None
    ) -> None:
        super().__init__(bus, clock)
        self.tailer = LogTailer(path or dbd_log_file())
        self._on_line = on_line

    def loop_once(self) -> None:
        lines = self.tailer.poll()
        if self.tailer.readable is None:
            return  # no log yet, or a just-created empty one: nothing to say, nothing to publish
        if not self.tailer.readable:
            if self.health != "disabled":
                self.set_health("disabled", "The game encrypts its log, so it is not used (the screen is read instead)")
            return
        if self.health == "disabled":
            self.set_health("ok", "Following the game log")
        for line in lines:
            self.bus.publish(LogLine(ts_ns=self.clock.now_ns(), text=line))
            if self._on_line:
                self._on_line(line)
