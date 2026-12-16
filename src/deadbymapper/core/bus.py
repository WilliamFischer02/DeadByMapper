"""Thread-safe publish/subscribe event bus.

* ``publish`` never blocks the caller (sensor threads stay real-time).
* Handlers run on ONE dispatcher thread, in publish order, so estimators need no locks
  for their own state. Handlers must be fast (< 1 ms typical). Heavy work belongs in a
  worker that publishes results back.
* ``synchronous=True`` dispatches inline - used by tests, the simulator and replay to get
  fully deterministic behaviour.
* A handler that raises is counted; it never kills the bus. Its FIRST traceback is logged (later ones
  only counted), and a handler that keeps raising (``KEEPS_RAISING`` errors) or a queue that lags more
  than ``LAG_DEGRADED_S`` is said as ``ServiceHealth("bus", "degraded")`` - once per change, never in a loop.
  A failing handler that has worked again for a while (``RECOVER_SUCCESSES`` calls, ``RECOVER_S``) is ok again.
"""

from __future__ import annotations

import contextlib
import logging
import queue
import threading
import time
from collections import defaultdict
from collections.abc import Callable
from typing import Any, TypeVar

from .events import Event, ServiceHealth

log = logging.getLogger(__name__)

E = TypeVar("E", bound=Event)
Handler = Callable[[Any], None]
_STOP = object()
KEEPS_RAISING = 3  # errors of one handler after which the bus says it is degraded (one error is not a fault)
LAG_DEGRADED_S = 1.0  # an event waited this long in the queue: degraded
LAG_RECOVERED_S = 0.25  # ... and ok again once events wait less than this
MAX_TRACKED_HANDLERS = 256  # failure counts kept per handler (beyond that: the total only)
# A handler that kept raising is well again after this many calls in a row without an error AND this long
# since its last one (review 17: it stayed "failing" for the whole run). Its count starts again from zero, so
# it takes KEEPS_RAISING new errors to be failing again: a rare error cannot flip the health back and forth.
RECOVER_SUCCESSES = 100
RECOVER_S = 30.0


class EventBus:
    def __init__(self, *, synchronous: bool = False, name: str = "bus") -> None:
        self._sync = synchronous
        self._name = name
        self._handlers: dict[type | None, list[Handler]] = defaultdict(list)
        self._lock = threading.RLock()
        self._queue: queue.SimpleQueue[Any] = queue.SimpleQueue()
        self._thread: threading.Thread | None = None
        self._dispatch_cache: dict[type, tuple[Handler, ...]] = {}
        self.error_count = 0
        self.published_count = 0
        self.max_lag_s = 0.0  # the longest wait of an event in the queue so far
        self._failures: dict[Any, int] = {}  # handler -> errors (bounded: MAX_TRACKED_HANDLERS)
        self._failing: dict[str, int] = {}  # handlers that keep raising: name -> errors (for the health detail)
        # the same handlers by key: [calls without an error since the last one, time of the last error, name]
        self._sick: dict[Any, list[Any]] = {}
        self._lagging = 0.0  # the lag that made the bus degraded; 0 = not lagging
        self._said: tuple[str, str] | None = None  # the last health published
        self._saying = False  # a health event is being dispatched (synchronous bus: no recursion)

    # ----------------------------------------------------------------- subscription
    def subscribe(self, event_type: type[E] | None, handler: Callable[[E], None]) -> Callable[[], None]:
        """Subscribe to an event class (and its subclasses). ``None`` = every event."""
        with self._lock:
            self._handlers[event_type].append(handler)
            self._dispatch_cache.clear()

        def unsubscribe() -> None:
            with self._lock, contextlib.suppress(ValueError):
                self._handlers[event_type].remove(handler)
            with self._lock:
                self._dispatch_cache.clear()

        return unsubscribe

    def _handlers_for(self, cls: type) -> tuple[Handler, ...]:
        cached = self._dispatch_cache.get(cls)
        if cached is not None:
            return cached
        with self._lock:
            out: list[Handler] = []
            for klass in cls.__mro__:
                out.extend(self._handlers.get(klass, ()))
            out.extend(self._handlers.get(None, ()))
            result = tuple(out)
            self._dispatch_cache[cls] = result
            return result

    # ----------------------------------------------------------------- publishing
    def publish(self, event: Event) -> None:
        self.published_count += 1
        if self._sync:
            self._dispatch(event)
        else:
            self._queue.put((time.monotonic(), event))

    def _dispatch(self, event: Event) -> None:
        if self._sick:  # only while a handler keeps raising: the hot path pays this one check
            self._dispatch_watching(event)
            return
        for handler in self._handlers_for(type(event)):
            try:
                handler(event)
            except Exception:
                self._failed(handler, event)

    def _dispatch_watching(self, event: Event) -> None:
        """``_dispatch`` that also counts the calls of failing handlers that did not raise (no event per call)."""
        sick = self._sick
        for handler in self._handlers_for(type(event)):
            try:
                handler(event)
            except Exception:
                self._failed(handler, event)
                continue
            try:
                key: Any = handler
                entry = sick.get(key)  # one hash per call (the usual handler is hashable)
            except TypeError:
                key = id(handler)
                entry = sick.get(key)
            if entry is None:
                continue
            entry[0] += 1
            if entry[0] >= RECOVER_SUCCESSES and time.monotonic() - entry[1] >= RECOVER_S:
                self._recovered(key, entry[2])

    @staticmethod
    def _key(handler: Handler) -> Any:
        try:
            hash(handler)
        except TypeError:  # an unhashable callable
            return id(handler)
        return handler

    def _recovered(self, key: Any, name: str) -> None:
        del self._sick[key]
        self._failures.pop(key, None)
        if not any(e[2] == name for e in self._sick.values()):  # another handler of that name may still fail
            self._failing.pop(name, None)
        log.info("[%s] handler %s works again", self._name, name)
        self._say_health()

    def _failed(self, handler: Handler, event: Event) -> None:
        self.error_count += 1
        key = self._key(handler)
        n = self._failures.get(key, 0) + 1
        if n == 1 and len(self._failures) >= MAX_TRACKED_HANDLERS:
            return  # too many failing handlers to track one by one: counted in the total only
        self._failures[key] = n
        if n == 1:
            log.exception("[%s] handler %r failed on %s", self._name, handler, type(event).__name__)
            return
        if n == KEEPS_RAISING:
            log.warning("[%s] handler %r keeps failing (%d errors) - further errors are only counted", self._name,
                        handler, n)  # fmt: skip
        if n >= KEEPS_RAISING:
            name = getattr(handler, "__qualname__", None) or repr(handler)
            first = name not in self._failing
            if first and len(self._failing) >= MAX_TRACKED_HANDLERS:
                return
            self._failing[name] = n
            if key in self._sick or len(self._sick) < MAX_TRACKED_HANDLERS:  # (many handlers can share a name)
                self._sick[key] = [0, time.monotonic(), name]
            if first:
                self._say_health()

    def _note_lag(self, lag_s: float) -> None:
        self.max_lag_s = max(self.max_lag_s, lag_s)
        if lag_s > LAG_DEGRADED_S and not self._lagging:
            self._lagging = lag_s
            log.warning("[%s] events wait %.1f s in the queue", self._name, lag_s)
            self._say_health()
        elif self._lagging and lag_s < LAG_RECOVERED_S:
            self._lagging = 0.0
            self._say_health()

    def _say_health(self) -> None:
        """Publish the bus's own health when it changed. Never re-entered: a health handler that raises while
        this is dispatched is counted, nothing more."""
        if self._saying:
            return
        parts = []
        if self._failing:
            names = sorted(self._failing)
            more = f" (+{len(names) - 3} more)" if len(names) > 3 else ""
            parts.append(f"handler keeps failing: {', '.join(names[:3])}{more}")
        if self._lagging:
            parts.append(f"events waited {self._lagging:.1f} s in the queue")
        said = ("degraded", "; ".join(parts)) if parts else ("ok", "")
        if said == self._said or (self._said is None and said[0] == "ok"):
            return
        self._said = said
        self._saying = True
        try:
            # (ts: perf_counter_ns, which is what core.clock.MonotonicClock reads)
            self.publish(ServiceHealth(ts_ns=time.perf_counter_ns(), service="bus", status=said[0], detail=said[1]))
        finally:
            self._saying = False

    # ----------------------------------------------------------------- lifecycle
    def start(self) -> None:
        if self._sync or self._thread is not None:
            return
        self._thread = threading.Thread(target=self._run, name=f"{self._name}-dispatch", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is _STOP:
                return
            t_put, event = item
            self._note_lag(time.monotonic() - t_put)
            self._dispatch(event)

    def stop(self, timeout: float = 2.0) -> None:
        if self._thread is None:
            return
        self._queue.put(_STOP)
        self._thread.join(timeout)
        self._thread = None

    def drain(self) -> None:
        """Dispatch everything queued so far on the calling thread (tests only)."""
        if self._thread is not None:
            raise RuntimeError("drain() is only valid when the dispatcher thread is not running")
        while True:
            try:
                item = self._queue.get_nowait()
            except queue.Empty:
                return
            if item is not _STOP:
                self._dispatch(item[1])
