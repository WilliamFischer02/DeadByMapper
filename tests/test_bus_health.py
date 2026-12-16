"""The bus says when it is unwell (m14/integrity, item 4): a handler that keeps raising, a queue that lags.
Before, handler errors were only counted (and every one logged with a full traceback)."""

from __future__ import annotations

import logging
import time

from deadbymapper.core import bus as bus_mod
from deadbymapper.core.bus import KEEPS_RAISING, EventBus
from deadbymapper.core.events import ServiceHealth, Tick


def _health(bus: EventBus) -> list[ServiceHealth]:
    got: list[ServiceHealth] = []
    bus.subscribe(ServiceHealth, got.append)
    return got


def test_one_error_is_not_a_fault_a_handler_that_keeps_raising_is(caplog):
    bus = EventBus(synchronous=True)
    health = _health(bus)

    def broken(_e):
        raise RuntimeError("boom")

    bus.subscribe(Tick, broken)
    with caplog.at_level(logging.WARNING, logger=bus_mod.__name__):
        bus.publish(Tick(ts_ns=1))
        assert health == [] and bus.error_count == 1  # a single error: counted and logged, not a health change
        for i in range(50):
            bus.publish(Tick(ts_ns=2 + i))
    assert bus.error_count == 51
    assert [(h.service, h.status) for h in health] == [("bus", "degraded")]  # said once, not per error
    assert "broken" in health[0].detail
    tracebacks = [r for r in caplog.records if r.exc_info]
    assert len(tracebacks) == 1  # the first traceback per handler, not every one
    assert len(caplog.records) <= 3  # (first traceback, "keeps failing", nothing per later error)


def test_a_health_handler_that_raises_does_not_recurse():
    bus = EventBus(synchronous=True)
    calls = []

    def bad_health(e):
        calls.append(e)
        raise RuntimeError("health handler broken")

    def broken(_e):
        raise RuntimeError("boom")

    bus.subscribe(ServiceHealth, bad_health)
    bus.subscribe(Tick, broken)
    for i in range(20):
        bus.publish(Tick(ts_ns=i))
    for i in range(20):
        bus.publish(ServiceHealth(ts_ns=i, service="x", status="ok"))
    assert len([c for c in calls if c.service == "bus"]) <= 2  # degraded (+ the detail naming the health handler)
    assert bus.error_count == 20 + len(calls)


def test_a_lagging_queue_is_degraded_and_recovers():
    bus = EventBus()
    health = _health(bus)
    slow_once = {"left": 1}

    def slow(_e):
        if slow_once["left"]:
            slow_once["left"] -= 1
            time.sleep(1.3)

    bus.subscribe(Tick, slow)
    bus.start()
    try:
        bus.publish(Tick(ts_ns=1))
        bus.publish(Tick(ts_ns=2))  # waits behind the slow handler: > 1 s in the queue
        deadline = time.monotonic() + 5
        while not health and time.monotonic() < deadline:
            time.sleep(0.02)
        bus.publish(Tick(ts_ns=3))  # no wait any more
        while len(health) < 2 and time.monotonic() < deadline:
            time.sleep(0.02)
    finally:
        bus.stop()
    assert [h.status for h in health] == ["degraded", "ok"]
    assert "queue" in health[0].detail and bus.max_lag_s > 1.0


def test_failure_bookkeeping_is_bounded():
    bus = EventBus(synchronous=True)
    for k in range(bus_mod.MAX_TRACKED_HANDLERS + 50):

        def h(_e, k=k):
            raise ValueError(k)

        bus.subscribe(Tick, h)
    for i in range(KEEPS_RAISING + 1):
        bus.publish(Tick(ts_ns=i))
    assert len(bus._failures) <= bus_mod.MAX_TRACKED_HANDLERS
    assert len(bus._failing) <= bus_mod.MAX_TRACKED_HANDLERS
