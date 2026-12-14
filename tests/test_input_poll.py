"""MouseDelta.reports, mouse poll-rate / stall diagnostics and how the learner uses them."""

from __future__ import annotations

import ctypes

import pytest

from deadbymapper.core.bus import EventBus
from deadbymapper.core.events import (
    Event,
    GameWindowChanged,
    MouseDelta,
    ServiceHealth,
    from_record,
    to_record,
)
from deadbymapper.input import poll_stats as ps
from deadbymapper.input import rawparse as rp
from deadbymapper.input.keymap import KeyMap
from deadbymapper.input.privacy import InputGate
from deadbymapper.input.raw_input import RawInputListener, RawInputProcessor

GAME = 0x1234
OTHER = 0x9999
MS = 1_000_000


def _buf(data: bytes) -> ctypes.Array[ctypes.c_uint64]:
    arr = (ctypes.c_uint64 * ((len(data) + 7) // 8))()
    ctypes.memmove(arr, data, len(data))
    return arr


def _proc(fg: dict[str, int]) -> tuple[RawInputProcessor, list[Event]]:
    bus = EventBus(synchronous=True)
    out: list[Event] = []
    bus.subscribe(None, out.append)
    gate = InputGate(KeyMap.load().allowed_vks(), lambda: fg["hwnd"])
    gate.on_game_window(GameWindowChanged(ts_ns=0, hwnd=GAME, client_rect=None, focused=True))
    return RawInputProcessor(bus, gate), out


# --------------------------------------------------------------------------- MouseDelta.reports
def test_reports_round_trip_and_old_records_default_to_one():
    e = MouseDelta(ts_ns=7, dx=3, dy=-2, reports=12)
    assert from_record(to_record(e)) == e
    old = to_record(MouseDelta(ts_ns=7, dx=3, dy=-2))
    old.pop("reports", None)  # a record written before the field existed
    back = from_record(old)
    assert isinstance(back, MouseDelta) and back.reports == 1 and (back.dx, back.dy) == (3, -2)


def test_the_batched_path_counts_the_reports_it_sums():
    proc, out = _proc({"hwnd": GAME})
    msgs = [rp.pack_mouse(1, 0)] * 7 + [rp.pack_mouse(0, 0)] * 2 + [rp.pack_mouse(button_flags=0x0001)]
    msgs += [rp.pack_mouse(-2, 0)] * 3
    data = rp.pack_buffer(msgs)
    proc.process_buffer(_buf(data), len(data), len(msgs), 5)
    deltas = [e for e in out if isinstance(e, MouseDelta)]
    assert [(d.dx, d.reports) for d in deltas] == [(7, 9), (-6, 3)]  # zero-motion reports are reports too
    # per-message path: one report each
    proc.process_message(_buf(rp.pack_mouse(4, 4)), 48, 9)
    assert out[-1] == MouseDelta(ts_ns=9, dx=4, dy=4, reports=1)


def test_reports_from_other_windows_are_not_counted():
    fg = {"hwnd": OTHER}
    proc, out = _proc(fg)
    data = rp.pack_buffer([rp.pack_mouse(1, 1)] * 10)
    proc.process_buffer(_buf(data), len(data), 10, 5)
    assert not out and proc.poll.take().reports == 0


# --------------------------------------------------------------------------- poll stats
def _move(stats: ps.MousePollStats, t0_ns: int, seconds: float, hz: int, batch_ms: float = 5.0) -> int:
    """A mouse moving continuously at ``hz`` reports per second, drained every ``batch_ms``."""
    t = t0_ns
    per = max(1, round(hz * batch_ms / 1000))
    for _ in range(int(seconds * 1000 / batch_ms)):
        t += int(batch_ms * MS)
        stats.add(t, per)
    return t


@pytest.mark.parametrize("hz", [125, 500, 1000, 4000, 8000])
def test_poll_rate_is_measured_and_snapped(hz):
    s = ps.MousePollStats()
    _move(s, 0, 1.0, hz, batch_ms=8.0 if hz == 125 else 5.0)
    out = s.take()
    assert out.poll_hz == hz and not out.stalls
    assert out.longest_gap_s < 0.02


def test_a_late_delivery_is_a_stall_and_a_rest_is_not():
    s = ps.MousePollStats()
    t = _move(s, 0, 1.0, 1000)
    s.take()  # learn the poll rate
    t = _move(s, t, 0.3, 1000)
    t += 300 * MS  # the listener was held up for 300 ms ...
    s.add(t, 300)  # ... and the queued reports arrive at once
    t = _move(s, t, 0.3, 1000)
    out = s.take()
    assert out.poll_hz == 1000 and len(out.stalls) == 1
    assert out.stalls[0][1] == pytest.approx(0.3) and out.worst_stall_s == pytest.approx(0.3)
    assert out.longest_gap_s == pytest.approx(0.3)
    # the player stops the mouse for 300 ms and moves again: the first batch holds a handful of reports
    t = _move(s, t, 0.3, 1000)
    t += 300 * MS
    s.add(t, 5)
    _move(s, t, 0.3, 1000)
    out = s.take()
    assert not out.stalls and out.longest_gap_s < 0.02
    # a long rest is never a stall, whatever follows
    t2 = _move(s, 0, 0.2, 1000)
    s.add(t2 + 5_000 * MS, 5000)
    assert not s.take().stalls


def test_a_burst_after_a_stall_does_not_inflate_the_rate():
    s = ps.MousePollStats()
    t = _move(s, 0, 1.0, 1000)
    s.add(t + 1, 1300)  # a second drain microseconds later (64 KiB buffer was full)
    assert s.take().poll_hz == 1000


def test_health_note_is_stable_and_says_what_matters():
    quiet = ps.PollSummary(0, 0.0, 0, 0.0, ())
    assert ps.health_note(quiet) == ""
    assert ps.health_note(ps.PollSummary(900, 990.0, 1000, 0.007, ())) == "mouse ~1000 Hz"
    assert ps.health_note(ps.PollSummary(900, 990.0, 1000, 0.071, ())) == "mouse ~1000 Hz, longest gap 70 ms"
    stalled = ps.PollSummary(900, 990.0, 1000, 0.62, ((5, 0.62),))
    assert ps.health_note(stalled) == "mouse ~1000 Hz, input stall 620 ms"
    assert ps.nominal_rate(1130) == 1000 and ps.nominal_rate(3100) == 4000 and ps.nominal_rate(300) == 250
    assert ps.nominal_rate(0) == 0


def test_the_listener_reports_a_stall_as_degraded_every_time():
    bus = EventBus(synchronous=True)
    health: list[ServiceHealth] = []
    bus.subscribe(ServiceHealth, health.append)

    class _Clock:
        def now_ns(self) -> int:
            return 1

    fg = {"hwnd": GAME}
    lst = RawInputListener(bus, _Clock(), foreground_hwnd=lambda: fg["hwnd"], now_s=lambda: 0.0)
    lst.bus.publish(GameWindowChanged(ts_ns=2, hwnd=GAME, client_rect=None, focused=True))
    lst._health_tick(initial=True)
    poll = lst.processor.poll
    t = _move(poll, 0, 1.0, 1000)
    lst._health_tick()
    assert health[-1].status == "ok" and "mouse ~1000 Hz" in health[-1].detail
    for _ in range(2):  # the same stall text twice in a row is still two reports
        t = _move(poll, t, 0.2, 1000)
        t += 400 * MS
        poll.add(t, 400)
        n = len(health)
        lst._health_tick()
        assert len(health) == n + 1
        assert health[-1].status == "degraded" and "input stall 400 ms" in health[-1].detail
    t = _move(poll, t, 0.5, 1000)
    lst._health_tick()
    assert health[-1].status == "ok" and "stall" not in health[-1].detail


# --------------------------------------------------------------------------- the learner
def test_the_turn_rate_learner_skips_input_stalls():
    from deadbymapper.learning.learners import mouse_yaw as my

    class _S:
        def __init__(self, events: list) -> None:
            self.events = events

        def events_of(self, cls, a=None, b=None):
            return [e for e in self.events if isinstance(e, cls)]

    s = 1_000_000_000
    events = [
        ServiceHealth(ts_ns=100 * s, service="input.raw", status="ok", detail="listening - mouse ~1000 Hz"),
        ServiceHealth(ts_ns=120 * s, service="input.raw", status="degraded", detail="x - input stall 600 ms"),
        ServiceHealth(ts_ns=121 * s, service="capture.wgc", status="ok", detail="input stall 900 ms"),  # not ours
        ServiceHealth(ts_ns=500 * s, service="input.raw", status="degraded", detail="input stall 300 ms"),
    ]
    got = my.input_stall_intervals(_S(events), 50 * s, 400 * s)  # type: ignore[arg-type]
    assert got == [(int(120 * s - 2.6 * s), 120 * s)]
    assert my.input_stall_intervals(_S(events[:1]), 0, 1000 * s) == []  # type: ignore[arg-type]
