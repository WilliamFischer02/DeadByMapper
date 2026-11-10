"""Background digest worker: turns finished learn sessions into knowledge without the player doing
anything, and never competes with the game for CPU during a trial.

Thread ``learn.digest`` wakes every ``poll_s`` (or when ``request()`` is called):
  * a trial is running or loading (``busy()``)  -> state "waiting", do nothing;
  * otherwise digest the oldest pending session (never the one being recorded), re-aggregate, prune
    raw media down to the budget, refresh the view.
The view (``LearnView`` parts) is an immutable snapshot swapped under a lock; the UI polls it.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.lifecycle import Service
from . import digest as dg
from .learner import Learner
from .store import KnowledgeStore
from .view import LearnTopic

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class DigestView:
    sessions_digested: int = 0
    sessions_pending: int = 0
    trials_learned: int = 0
    media_gb: float = 0.0
    state: str = "idle"  # "idle" | "waiting" | "digesting" | "error"
    detail: str = ""
    topics: tuple[LearnTopic, ...] = ()
    last_gain: tuple[str, ...] = field(default_factory=tuple)


def topics_of(store: KnowledgeStore, learners: list[Learner], previous: dict[str, float]) -> tuple[LearnTopic, ...]:
    """One player-facing topic per learner that knows something. ``previous`` (learner -> level before
    the last digest) gives the trend."""
    out = []
    for ln in learners:
        knowledge = store.section(ln.name)
        lines = ln.describe(knowledge) if knowledge else []
        if not lines:
            continue
        level_fn = getattr(ln, "level", None)
        level = float(level_fn(knowledge)) if callable(level_fn) else 0.0
        level = min(max(level, 0.0), 1.0)
        out.append(
            LearnTopic(
                key=ln.name,
                title=str(getattr(ln, "title", ln.name.replace("_", " ").capitalize())),
                detail=lines[0],
                level=level,
                trend=level - previous.get(ln.name, level),
            )
        )
    return tuple(out)


class LearnService(Service):
    name = "learn.digest"

    def __init__(
        self,
        bus: EventBus,
        clock: Clock,
        *,
        store: KnowledgeStore | None = None,
        learners: list[Learner] | None = None,
        root: Path | None = None,
        keep_media_gb: float = 10.0,
        auto: bool = True,
        busy: Callable[[], bool] | None = None,
        poll_s: float = 5.0,
        on_digested: Callable[[], None] | None = None,
    ) -> None:
        super().__init__(bus, clock)
        self.store = store or KnowledgeStore()
        self.learners = learners if learners is not None else dg.default_learners()
        self.root = root
        self.keep_media_gb = keep_media_gb
        self.auto = auto
        self.busy = busy or (lambda: False)
        self.poll_s = poll_s
        self.on_digested = on_digested  # called on the digest thread after knowledge was rebuilt
        self.active_session: str | None = None  # being recorded right now - never digested or pruned
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._view = DigestView()
        self._levels: dict[str, float] = {}
        self._last_gain: tuple[str, ...] = ()
        self._failed: set[str] = set()  # sessions that raised: not retried until restart
        self._tidied = False  # empty sessions left by an earlier run are looked for once

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        self._stop.clear()
        self._refresh("idle", "")
        self._thread = threading.Thread(target=self._run, name=self.name, daemon=True)
        self._thread.start()
        self.set_health("ok", "Learning: idle")

    def stop(self) -> None:
        self._stop.set()
        self._wake.set()
        if self._thread is not None:
            self._thread.join(timeout=10.0)
            self._thread = None
        self.set_health("down", "stopped")

    def request(self) -> None:
        """Look for work now (a session just finished)."""
        self._wake.set()

    def view(self) -> DigestView:
        with self._lock:
            return self._view

    # ------------------------------------------------------------------ worker
    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                self.step()
            except Exception as exc:  # degrade, never crash
                log.exception("learn digest worker failed")
                self._refresh("error", f"{type(exc).__name__}: {exc}")
                self.set_health("degraded", f"Learning paused: {type(exc).__name__}: {exc}")
            self._wake.wait(self.poll_s)
            self._wake.clear()

    def _pending(self) -> list[Path]:
        return [
            d
            for d in dg.pending_sessions(self.store, self.learners, self.root)
            if d.name != self.active_session and d.name not in self._failed
        ]

    def step(self) -> bool:
        """One unit of work. Returns True if a session was digested (tests call this directly)."""
        if not self.auto:
            self._refresh("idle", "")
            return False
        pending = self._pending()
        if not pending:
            if not self._tidied and not self.busy():
                self._tidied = True
                self._discard_empty()
            self._refresh("idle", "")
            return False
        if self.busy():
            self._refresh("waiting", "Waiting for the trial to end")
            return False
        session_dir = pending[0]
        self._refresh("digesting", f"Learning from {session_dir.name}")
        self.set_health("ok", f"Learning from {session_dir.name}")
        before = {ln.name: 0.0 for ln in self.learners}  # a topic that did not exist yet starts from zero
        before.update({t.key: t.level for t in self.view().topics})
        report = dg.digest_session(
            session_dir, self.store, self.learners, should_stop=lambda: self._stop.is_set() or self.busy()
        )
        if report.errors:
            self._failed.add(session_dir.name)
            log.warning("digest of %s had errors: %s", session_dir.name, report.errors)
        if "interrupted" in report.skipped.values():
            self._refresh("waiting", "Waiting for the trial to end")
            return False
        self._levels = before
        self._last_gain = tuple(report.gains)
        protect = (self.active_session,) if self.active_session else ()
        pruned = dg.prune_media(self.store, self.keep_media_gb, self.learners, self.root, protect=protect)
        if pruned:
            log.info("pruned raw media of %d digested session(s)", len(pruned))
        self._discard_empty()
        self._refresh("idle", "")
        self.set_health("ok", f"Learned from {session_dir.name} in {report.seconds:.0f} s")
        if self.on_digested is not None:
            try:
                self.on_digested()
            except Exception:
                log.exception("on_digested callback failed")
        if len(pending) > 1:
            self._wake.set()  # keep going
        return True

    def _discard_empty(self) -> None:
        """A session in which nothing was played (the game sat in a menu) is not worth a byte once the
        learners have looked at it."""
        protect = (self.active_session,) if self.active_session else ()
        try:
            dg.discard_empty_sessions(self.store, self.learners, self.root, protect=protect)
        except OSError:
            log.warning("could not tidy the recordings folder", exc_info=True)

    def _refresh(self, state: str, detail: str) -> None:
        ledger = self.store.ledger()
        sessions = ledger["sessions"]
        try:
            pending = len(self._pending())
        except OSError:
            pending = 0
        trials = int(self.store.section("sessions").get("trials", 0))
        try:
            gb = dg.media_bytes(self.root) / 1e9
        except OSError:
            gb = 0.0
        view = DigestView(
            sessions_digested=len(sessions),
            sessions_pending=pending,
            trials_learned=trials,
            media_gb=round(gb, 2),
            state=state,
            detail=detail,
            topics=topics_of(self.store, self.learners, self._levels),
            last_gain=self._last_gain,
        )
        with self._lock:
            self._view = view
