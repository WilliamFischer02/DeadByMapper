"""The game encrypts DeadByDaylight.log on current builds: we must notice, publish nothing from it,
and say so - and keep working if a (future or past) build writes plain text again."""

from __future__ import annotations

import os

from deadbymapper.core.bus import EventBus
from deadbymapper.core.clock import ManualClock
from deadbymapper.core.events import LogLine, ServiceHealth
from deadbymapper.gamelink.log_tail import LogTailer, LogTailService, looks_like_text


def test_text_sniffing():
    assert looks_like_text(b"")
    assert looks_like_text(b"[2026.11.09-23.48.04:123][  0]LogInit: Display: Running engine\r\n")
    assert looks_like_text("LogInit: café – ok\n".encode())
    assert looks_like_text("LogInit: Display\r\n".encode("utf-16-le"), "utf-16-le")
    assert not looks_like_text(os.urandom(4096))


def test_encrypted_log_is_never_read(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(os.urandom(8192))
    t = LogTailer(log, start_at_end=False)
    assert t.poll() == [] and t.readable is False
    with log.open("ab") as f:
        f.write(os.urandom(4096) + b"\nLogInit: this plain line is inside an encrypted file\n")
    assert t.poll() == []  # still nothing: the file as a whole is not text


def test_a_log_that_is_empty_when_first_seen_is_judged_before_anything_is_read(tmp_path):
    """The game creates the log before writing to it. Seen empty (the app started first), it must
    stay undecided - and when the first bytes turn out to be ciphertext, nothing is published."""
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(b"")
    for start_at_end in (True, False):
        t = LogTailer(log, start_at_end=start_at_end)
        assert t.poll() == [] and t.readable is None
        log.write_bytes(os.urandom(4096) + b"\nLogInit: looks like a line\n")
        assert t.poll() == [] and t.readable is False
        with log.open("ab") as f:
            f.write(b"\nLogInit: another\n" + os.urandom(512))
        assert t.poll() == []
        log.write_bytes(b"")


def test_an_empty_log_that_turns_out_to_be_text_is_read_from_its_start(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(b"")
    t = LogTailer(log)  # start_at_end: but there was nothing to skip
    assert t.poll() == [] and t.readable is None
    log.write_bytes(b"LogInit: one\nLogInit: two\n")
    assert t.poll() == ["LogInit: one", "LogInit: two"] and t.readable is True


def test_text_that_turns_into_ciphertext_mid_file_is_dropped_unpublished(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(b"LogInit: plain header line\n")
    t = LogTailer(log, start_at_end=False)
    assert t.poll() == ["LogInit: plain header line"]
    with log.open("ab") as f:
        f.write(os.urandom(4096) + b"\n")
    assert t.poll() == [] and t.readable is False
    with log.open("ab") as f:
        f.write(b"LogInit: late plain line\n")
    assert t.poll() == []  # stays closed for this file


def test_service_publishes_nothing_for_a_log_created_empty_then_encrypted(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(b"")
    bus = EventBus(synchronous=True)
    seen: list[object] = []
    bus.subscribe(LogLine, seen.append)
    bus.subscribe(ServiceHealth, seen.append)
    svc = LogTailService(bus, ManualClock(), path=log)
    svc.loop_once()
    assert seen == []
    with log.open("ab") as f:
        f.write(os.urandom(8192))
    svc.loop_once()
    svc.loop_once()
    assert [type(e).__name__ for e in seen] == ["ServiceHealth"]
    assert isinstance(seen[0], ServiceHealth) and seen[0].status == "disabled"


def test_ciphertext_behind_a_utf16_bom_is_not_text(tmp_path):
    """Random bytes decoded as UTF-16 are almost all valid code points, so 'does it decode' is not
    enough: about 1 launch in 32,000 an encrypted log starts with FF FE."""
    import codecs

    assert not looks_like_text(os.urandom(4096), "utf-16-le")
    assert not looks_like_text(os.urandom(64), "utf-16-le")  # too short for entropy: caught by where it lands
    assert looks_like_text("LogInit: Display: café – ok\r\n".encode("utf-16-le") * 20, "utf-16-le")
    for first_write in (os.urandom(1 << 16), os.urandom(120)):
        log = tmp_path / f"bom_{len(first_write)}.log"
        log.write_bytes(codecs.BOM_UTF16_LE + first_write)
        t = LogTailer(log, start_at_end=False)
        assert t.poll() == [] and t.readable is False
    # the BOM arrives alone first, the ciphertext afterwards
    log = tmp_path / "bom_then_garbage.log"
    log.write_bytes(codecs.BOM_UTF16_LE)
    t = LogTailer(log, start_at_end=False)
    assert t.poll() == [] and t.readable is None
    with log.open("ab") as f:
        f.write(os.urandom(8192))
    assert t.poll() == [] and t.readable is False
    # and a real UTF-16 log is still read
    log = tmp_path / "utf16.log"
    log.write_bytes(codecs.BOM_UTF16_LE + "LogInit: one\r\nLogInit: two\r\n".encode("utf-16-le"))
    assert LogTailer(log, start_at_end=False).poll() == ["LogInit: one", "LogInit: two"]


def test_a_recreated_plain_log_is_read_again(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(os.urandom(8192))
    t = LogTailer(log, start_at_end=False)
    assert t.poll() == [] and not t.readable
    log.write_bytes(b"LogInit: one\nLogInit: two\n")  # smaller file = recreated on launch
    assert t.poll() == ["LogInit: one", "LogInit: two"] and t.readable


def test_service_reports_disabled_and_publishes_no_lines(tmp_path):
    log = tmp_path / "DeadByDaylight.log"
    log.write_bytes(os.urandom(8192))
    bus = EventBus(synchronous=True)
    seen: list[object] = []
    bus.subscribe(LogLine, seen.append)
    bus.subscribe(ServiceHealth, seen.append)
    svc = LogTailService(bus, ManualClock(), path=log)
    svc.loop_once()
    svc.loop_once()
    assert [type(e) for e in seen] == [ServiceHealth]
    health = seen[0]
    assert isinstance(health, ServiceHealth) and health.status == "disabled" and "encrypts" in health.detail
    log.write_bytes(b"LogInit: hello\n")
    svc.loop_once()
    assert [type(e).__name__ for e in seen[1:]] == ["ServiceHealth", "LogLine"]
