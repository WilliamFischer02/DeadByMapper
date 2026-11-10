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
