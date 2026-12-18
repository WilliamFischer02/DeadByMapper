"""Background digest: turns finished learn sessions into knowledge without the player doing anything,
and never competes with the game - or with the app's own live pipeline - for the processor.

Thread ``learn.digest`` wakes every ``poll_s`` (or when ``request()`` is called):
  * a trial is running or loading (``busy()``)  -> state "waiting", nothing is started;
  * otherwise the oldest pending session (never the one being recorded) is digested, the knowledge
    re-aggregated, raw media pruned down to the budget, the view refreshed.

In the app the digest itself runs in a WORKER PROCESS (``isolate=True``, learning/worker.py): this
thread only starts it, holds the pause flag up while a trial loads or runs, and reads its result. As
a thread in the app's own interpreter the digest took the interpreter lock from the live threads: the
capture fell to 3 frames a second and a 75-second aggregate lasted 40 minutes (2026-11-10). Without
``isolate`` (tests, tools) the digest runs on this thread and is abandoned when a trial starts.
The view (``LearnView`` parts) is an immutable snapshot swapped under a lock; the UI polls it.
"""

from __future__ import annotations

import contextlib
import logging
import subprocess
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from ..core.bus import EventBus
from ..core.clock import Clock
from ..core.lifecycle import Service
from . import digest as dg
from . import worker as wk
from .learner import Learner
from .lock import digest_running, knowledge_lock
from .store import KnowledgeStore
from .view import LearnTopic, MapProgress, map_progress

log = logging.getLogger(__name__)

WORKER_POLL_S = 0.5  # how often the pause flag follows the game while a worker runs
STOP_GRACE_S = 3.0  # the app is closing: this long for the worker to stop by itself, then it is ended
MAX_WORKER_TRIES = 3  # a worker that stops early without being told to is started this often, no more
PAUSED = "Paused while you play"
HELD = "Waiting: the knowledge folder is in use by another DeadByMapper tool"  # (a forget, a digest started by hand)
HELD_BACKOFF_MAX_S = 60.0  # while another holder keeps the lock, it is looked at less and less often, up to this


@dataclass(frozen=True, slots=True)
class DigestView:
    sessions_digested: int = 0
    sessions_pending: int = 0
    trials_learned: int = 0
    media_gb: float = 0.0
    extracted_gb: float = 0.0
    state: str = "idle"  # "idle" | "waiting" | "digesting" | "error"
    detail: str = ""
    topics: tuple[LearnTopic, ...] = ()
    last_gain: tuple[str, ...] = field(default_factory=tuple)
    maps: tuple[MapProgress, ...] = ()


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
        keep_extracted_gb: float = 15.0,
        auto: bool = True,
        busy: Callable[[], bool] | None = None,
        poll_s: float = 5.0,
        on_digested: Callable[[], None] | None = None,
        isolate: bool = False,
        control: Path | None = None,
    ) -> None:
        super().__init__(bus, clock)
        self.store = store or KnowledgeStore()
        self.learners = learners if learners is not None else dg.default_learners()
        self.root = root
        self.keep_media_gb = keep_media_gb
        self.keep_extracted_gb = keep_extracted_gb
        self._kept_bytes: int | None = None  # what stays beside the raw media (``_measure_kept``)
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
        # The digest in a process of its own (the app). It runs the DEFAULT learners on the store's
        # folder; custom learners (tests) need the in-process path.
        self.isolate = isolate
        self._control = control  # flags + result of the worker (default: <user folder>/run)
        self._spawn = wk.spawn
        self._owed_failed = False  # rebuilding owed sections raised: not retried until restart
        # sections whose aggregate raised in this run of the app: no owed-only pass for them until a session is digested
        # (that digest tries them again, ``digest.MAX_AGGREGATE_TRIES`` in all) - never a worker every few seconds
        self._sections_failed: set[str] = set()
        self._gave_up: dict[str, int] = {}  # session -> workers that stopped early without being told to
        self._tidied = False  # empty sessions left by an earlier run are looked for once
        self._compress_due = True  # finished sessions' events to compress: at the start, after a prune, left over
        self._housekeeping_due = False  # prune / tidy / compress / thin skipped because the lock was held: next poll
        self._held_backoff = 0.0  # seconds: another holder of the knowledge lock (``learning/lock.py``) is
        self._held_until = 0.0  # ... not looked for again before this ``time.monotonic()``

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
            except PermissionError:
                # The worker (or a virus scanner) has a knowledge file open this instant and the retries
                # ran out: nothing is wrong, the next poll looks again.
                log.warning("knowledge folder busy - looking again at the next poll", exc_info=True)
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
        owed = [] if pending else self._owed()
        if not pending and not owed:
            due = not self._tidied or self._compress_due or self._housekeeping_due
            if due and not self.busy() and not self._housekeep(full=self._housekeeping_due):
                return False  # held: said as waiting, tried again at the next poll
            self._refresh("idle", "")
            return False
        if self.busy():
            self._refresh("waiting", "Waiting for the trial to end")
            return False
        if self._held():
            return False  # another tool holds the knowledge folder: no worker exe every few seconds
        if self._housekeeping_due and not self._housekeep(full=True):
            return False
        session_dir = pending[0] if pending else None  # None: only sections a stopped digest left owing
        name = session_dir.name if session_dir is not None else ""
        label = f"Learning from {name}" if name else "Putting together what was learned"
        self._refresh("digesting", label)
        self.set_health("ok", label)
        before = {ln.name: 0.0 for ln in self.learners}  # a topic that did not exist yet starts from zero
        before.update({t.key: t.level for t in self.view().topics})
        # more sessions behind this one: heavy sections wait and are rebuilt once, by the last digest
        report = self._digest(session_dir, label, defer_heavy=len(pending) > 1)
        if report is None:
            return False  # the app is closing
        if report.skipped.get("*") == dg.BUSY:
            # a forget (or a digest started by hand) took the knowledge folder after the probe: nothing was done,
            # nothing failed - looked at again after the back-off (never counted toward any give-up)
            self._back_off()
            return False
        if report.errors:
            if name:
                self._failed.add(name)
            else:
                self._owed_failed = True
            log.warning("digest of %s had errors: %s", name or "owed sections", report.errors)
        if name and not report.errors:
            self._sections_failed.clear()  # a session's digest tried the failed sections again
        self._sections_failed |= set(report.failed_aggregates)
        if "interrupted" in report.skipped.values():
            if self.isolate and not self._stop.is_set():
                # A worker only stops when the app closes or is gone. One that stops although we are
                # here would be started again every few seconds for ever: three tries, then it waits
                # for the next start of the app.
                self._gave_up[name] = self._gave_up.get(name, 0) + 1
                if self._gave_up[name] >= MAX_WORKER_TRIES:
                    self._give_up(name, "the digest worker keeps stopping early")
            self._refresh("waiting", "Waiting for the trial to end")
            return False
        if (
            session_dir is not None
            and not report.errors
            and dg.needs_digest(session_dir, self.store, self.learners, stamps=False)
        ):
            # Finished without an error and still not done: a learner that can never run on this session. (A
            # learner's input stamp that changed meanwhile - the player moved a generator during the digest -
            # is not that: the next poll redoes it.)
            self._give_up(name, "the digest finished but the session is still not learned from")
        self._levels = before
        self._last_gain = tuple(report.gains)
        self._compress_due = True
        if self._housekeep(full=True):
            self._refresh("idle", "")
        done = f"Learned from {name}" if name else "Knowledge rebuilt"
        trouble = self._section_trouble(report)
        if report.errors:
            self.set_health("degraded", f"{done}, but not everything worked: {'; '.join(report.errors.values())}")
        elif trouble:
            self.set_health("degraded", f"{done}, but {trouble} (logs/digest.log)")
        else:
            self.set_health("ok", f"{done} in {report.seconds:.0f} s")
        if self.on_digested is not None:
            try:
                self.on_digested()
            except Exception:
                log.exception("on_digested callback failed")
        if len(pending) > 1:
            self._wake.set()  # keep going
        return True

    def _section_trouble(self, report: dg.DigestReport) -> str:
        """Words for sections whose rebuild raised: tried again by the next digests, then it waits for new evidence."""
        if not report.failed_aggregates:
            return ""
        try:
            fails = dg.aggregate_failures(self.store)
        except OSError:
            fails = {}
        parts = []
        for n in sorted(report.failed_aggregates):
            tries = int(fails.get(n, {}).get("tries", 1))
            more = "waits for new trials" if tries >= dg.MAX_AGGREGATE_TRIES else "tried again after the next trial"
            parts.append(f"{n} could not be rebuilt ({tries} of {dg.MAX_AGGREGATE_TRIES} tries, {more})")
        return "; ".join(parts)

    def _give_up(self, name: str, why: str) -> None:
        """Not again until the app is started the next time (never a process every five seconds)."""
        if name:
            self._failed.add(name)
        else:
            self._owed_failed = True
        log.warning("digest of %s: %s - not retried until the next start", name or "owed sections", why)
        self.set_health("degraded", f"Learning from {name or 'earlier sessions'} is on hold: {why} (logs/digest.log)")

    def _owed(self) -> list[str]:
        if self._owed_failed:
            return []
        known = {ln.name for ln in self.learners}
        return [n for n in dg.aggregates_owed(self.store) if n in known and n not in self._sections_failed]

    def _digest(self, session_dir: Path | None, label: str, *, defer_heavy: bool = False) -> dg.DigestReport | None:
        """Digest one session (or rebuild what is owed). None: stopped because the app is closing."""
        if self.isolate:
            return self._digest_in_worker(session_dir, label, defer_heavy=defer_heavy)

        def stop() -> bool:
            return self._stop.is_set() or self.busy()

        if session_dir is None:
            return dg.finish_aggregates(self.store, self.learners, should_stop=stop)
        return dg.digest_session(session_dir, self.store, self.learners, should_stop=stop, defer_heavy=defer_heavy)

    def _digest_in_worker(
        self, session_dir: Path | None, label: str, *, defer_heavy: bool = False
    ) -> dg.DigestReport | None:
        name = session_dir.name if session_dir is not None else ""
        control = self._control or wk.control_dir()
        wk.set_flag(control, wk.PAUSE_FLAG, False)
        wk.set_flag(control, wk.STOP_FLAG, False)
        (control / wk.RESULT_FILE).unlink(missing_ok=True)
        args = ["--session", str(session_dir)] if session_dir is not None else ["--aggregates"]
        if session_dir is not None and defer_heavy:
            args.append("--defer-heavy")
        token = uuid.uuid4().hex[:12]  # the result must be THIS worker's (an older one may still be leaving)
        args += ["--knowledge", str(self.store.root), "--control", str(control), "--token", token]
        failed = dg.DigestReport(session=name)
        try:
            proc = self._spawn(args)
        except OSError as exc:
            failed.errors["worker"] = f"could not start the digest worker: {exc}"
            return failed
        paused = False
        try:
            while True:
                try:
                    proc.wait(timeout=WORKER_POLL_S)
                    break
                except subprocess.TimeoutExpired:
                    pass
                if self._stop.is_set():
                    wk.set_flag(control, wk.STOP_FLAG, True)
                    try:
                        proc.wait(timeout=STOP_GRACE_S)
                    except subprocess.TimeoutExpired:
                        proc.kill()  # our own child; what it had finished is in the ledger
                        proc.wait(timeout=5.0)
                    return None
                busy = bool(self.busy())
                if busy != (control / wk.PAUSE_FLAG).exists():
                    wk.set_flag(control, wk.PAUSE_FLAG, busy)  # every poll: a flag that could not be set or
                if busy != paused:  # removed once is put right half a second later
                    paused = busy
                    self._refresh("waiting" if busy else "digesting", PAUSED if busy else label)
        finally:
            wk.set_flag(control, wk.PAUSE_FLAG, False)
            if proc.stdin is not None:  # our end of the pipe the worker watches (never written to)
                with contextlib.suppress(OSError):
                    proc.stdin.close()
        result = wk.read_result(control)
        if result is not None and result.get("token") != token:
            result = None  # somebody else's
        if result is None or "crashed" in result:
            why = (
                result["crashed"]
                if result
                else f"the digest worker ended without a result (exit code {proc.returncode})"
            )
            failed.errors["worker"] = f"{why} - see logs/digest.log"
            return failed
        return dg.DigestReport(
            session=str(result.get("session", name)),
            extracted=dict(result.get("extracted", {})),
            skipped=dict(result.get("skipped", {})),
            errors=dict(result.get("errors", {})),
            gains=list(result.get("gains", [])),
            metrics=dict(result.get("metrics", {})),
            seconds=float(result.get("seconds", 0.0)),
            failed_aggregates={str(k): str(v) for k, v in dict(result.get("failed_aggregates") or {}).items()},
        )

    def _control_dir(self) -> Path:
        return self._control or wk.control_dir()

    def _held(self) -> bool:
        """Does another tool hold the knowledge lock (a forget, ``tools/learn.py digest`` / ``rebuild``)? Then no worker
        is started (it would only wait a second and say busy): looked at again after a back-off that doubles up to
        ``HELD_BACKOFF_MAX_S`` while the holder stays. The probe is for this decision only - the worker still takes
        the lock itself, and forget / the tool wait a second for it, so the instant the probe holds it costs nobody."""
        if time.monotonic() < self._held_until:
            self._refresh("waiting", HELD)
            return True
        if digest_running(self._control_dir()):
            self._back_off()
            return True
        if self._held_backoff:
            log.info("the knowledge folder is free again")
        self._held_backoff = 0.0
        return False

    def _back_off(self) -> None:
        first = not self._held_backoff
        self._held_backoff = min(HELD_BACKOFF_MAX_S, max(self.poll_s, self._held_backoff * 2))
        self._held_until = time.monotonic() + self._held_backoff
        self._refresh("waiting", HELD)
        if first:  # said once, not at every poll (and never "Learning from <id>" while nothing learns)
            log.info("the knowledge folder is held by another tool: learning waits")
            self.set_health("ok", HELD)

    def _housekeep(self, *, full: bool) -> bool:
        """The app's own read-then-write housekeeping of the knowledge folder and the recordings - ``full``: prune the
        media, tidy empty sessions, compress finished events, thin extracted pictures; else only what is still due at
        the start (tidy once, compress left-overs). Under the knowledge lock, as the worker and forget are (review of
        m21, S-A: a forget between a pass's ledger read and its write was undone by it). Held by another tool: nothing
        is done or counted, it is due again (``_housekeeping_due``), the view says waiting; returns False.
        (The worker never runs meanwhile: this service starts it, after this returns.)"""
        with knowledge_lock(self._control_dir()) as got:
            if not got:
                self._housekeeping_due = self._housekeeping_due or full
                self._refresh("waiting", HELD)
                return False
            self._housekeeping_due = False
            protect = (self.active_session,) if self.active_session else ()
            if full:
                try:
                    pruned = dg.prune_media(self.store, self.keep_media_gb, self.learners, self.root, protect=protect)
                except OSError:  # the ledger is busy this instant: prune after the next digest
                    log.warning("could not prune recordings this time", exc_info=True)
                    pruned = []
                if pruned:
                    log.info("pruned raw media of %d digested session(s)", len(pruned))
            if full or not self._tidied:
                self._tidied = True
                self._discard_empty()
            if (full or self._compress_due) and not self.busy():
                self._compress_events()
            if full:
                self._thin_extracted()
        return True

    def _discard_empty(self) -> None:
        """A session in which nothing was played (the game sat in a menu) is not worth a byte once the
        learners have looked at it."""
        protect = (self.active_session,) if self.active_session else ()
        try:
            dg.discard_empty_sessions(self.store, self.learners, self.root, protect=protect)
        except OSError:
            log.warning("could not tidy the recordings folder", exc_info=True)

    def _compress_events(self) -> None:
        """Events of finished sessions (video gone, nothing to digest) -> gzip, a few seconds at a time, never in a
        trial (``digest.compress_pruned_events``)."""
        protect = (self.active_session,) if self.active_session else ()
        try:
            done, more = dg.compress_pruned_events(
                self.store, self.learners, self.root, protect=protect,
                should_stop=lambda: self._stop.is_set() or self.busy(),
            )  # fmt: skip
        except OSError:
            log.warning("could not compress events this time", exc_info=True)
            return
        if done:
            log.info("compressed the events of %d finished session(s)", len(done))
            self._kept_bytes = None  # measured again
        self._compress_due = more

    def _measure_kept(self) -> int:
        """Bytes of extracted data; measured once per digest (a walk of the evidence folder)."""
        self._kept_bytes = dg.kept_bytes(self.store, self.root)
        return self._kept_bytes

    def _thin_extracted(self) -> None:
        try:
            if self._measure_kept() > self.keep_extracted_gb * 1e9:
                gone = dg.thin_pictures(self.store, self.keep_extracted_gb, self.root)
                if gone:
                    log.info("extracted data over its limit: thinned %d picture set(s)", len(gone))
                    self._measure_kept()
        except OSError:
            log.warning("could not thin the extracted data this time", exc_info=True)

    def _refresh(self, state: str, detail: str) -> None:
        with self._lock:
            before = self._view
        try:
            digested = len(self.store.ledger()["sessions"])
        except OSError:  # a ledger that cannot be read raises (it is never "empty"): keep the last number
            digested = before.sessions_digested
        try:
            pending = len(self._pending())
        except OSError:
            pending = before.sessions_pending
        trials = int(self.store.section("sessions").get("trials", 0))
        try:
            kept = self._kept_bytes if self._kept_bytes is not None else self._measure_kept()
            gb = dg.media_bytes(self.root) / 1e9
        except OSError:
            gb, kept = 0.0, self._kept_bytes or 0
        view = DigestView(
            sessions_digested=digested,
            sessions_pending=pending,
            trials_learned=trials,
            media_gb=round(gb, 2),
            extracted_gb=round(kept / 1e9, 2),
            state=state,
            detail=detail,
            topics=topics_of(self.store, self.learners, self._levels),
            last_gain=self._last_gain,
            maps=map_progress(self.store.section("map_layout")),
        )
        with self._lock:
            self._view = view
