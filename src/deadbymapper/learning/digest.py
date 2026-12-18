"""Digest: recorded sessions -> evidence -> knowledge (see learner.py for the contract).

    digest_session(dir)   extract evidence of one session with every learner, then re-aggregate
    rebuild()             re-aggregate every section from the stored evidence (no media needed)
    pending_sessions()    learn sessions on disk that have not been (fully) digested yet
    prune_media()         delete raw video/audio of digested sessions, oldest first, down to a budget
    empty_sessions()      digested learn sessions in which nothing was played (menus only)
    discard_empty_sessions()   ... and delete them: a menu teaches nothing and is not worth a byte

A file named ``keep`` in a session folder protects it from both kinds of deletion.

The ledger records, per session, which learner version extracted how many items, so a session is
re-extracted exactly when a learner got better (version bump) and its media still exists.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..config.paths import recordings_dir
from ..recording.events_file import has_events, open_events
from . import labels as labels_mod
from . import rejected
from .labels import manual_labels
from .learner import DigestInterrupted, Learner, LearnerContext, ordered, pausing
from .session import SessionData
from .store import KnowledgeStore, read_json, write_json

log = logging.getLogger(__name__)

MEDIA_SUFFIXES = (".mp4", ".wav")
_MEDIA_IDX = ("frames.idx", "audio.idx")  # recording/media.py: one line per stored frame / block of sound
PRUNING_SUFFIX = ".pruning"  # a media file renamed aside by the pruner, about to be deleted
HARD_CEILING_FACTOR = 2.0  # above this multiple of the media budget even undigested sessions are pruned
NEWEST_KEPT = 10  # the newest sessions' video goes last, placed or not: the player may still want to look at it
MIN_PICTURE_SETS = 6  # per map: never thinned below this many trials' pictures
KEEP_MARKER = "keep"  # a file with this name in a session folder: never prune or discard this session
# Timeline items that do not mean a trial was played (see labels.py); every other kind does.
_NEUTRAL_KINDS = ("eval", "terror")
_MENU_STATES = ("menu", "lobby", "offline")
MIN_PLAY_KEY_EVENTS = 200  # this many recorded key reports = somebody was playing, whatever the screen said


@dataclass
class DigestReport:
    session: str
    extracted: dict[str, int] = field(default_factory=dict)  # learner -> items extracted now
    skipped: dict[str, str] = field(default_factory=dict)  # learner -> reason
    errors: dict[str, str] = field(default_factory=dict)  # learner -> error
    gains: list[str] = field(default_factory=list)  # player-facing lines
    metrics: dict[str, dict[str, float]] = field(default_factory=dict)
    seconds: float = 0.0
    failed_aggregates: dict[str, str] = field(default_factory=dict)  # section -> error (stays owed: _note_aggregates)

    @property
    def ok(self) -> bool:
        return not self.errors


def default_learners() -> list[Learner]:
    from .learners import all_learners

    return all_learners()


def _has_media(session_dir: Path) -> bool:
    return any(p.suffix in MEDIA_SUFFIXES for p in session_dir.glob("*"))


def _never_had_media(session_dir: Path) -> bool:
    """The recorder ran and stored not one frame and not one block of sound: the game was not running. Both index
    files must be there and empty - a session whose video was pruned keeps its indexes, and a folder without them
    was not written by the learn recorder (nothing is concluded from it)."""
    if _has_media(session_dir):
        return False
    try:
        return all((session_dir / name).is_file() and (session_dir / name).stat().st_size == 0 for name in _MEDIA_IDX)
    except OSError:
        return False


def _kept(session_dir: Path) -> bool:
    return (session_dir / KEEP_MARKER).exists()


def _explicit_record(session_dir: Path) -> bool:
    """Recorded on purpose (``--record``), even if learn mode added picture and sound to it."""
    try:
        meta = json.loads((session_dir / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(meta, dict) and bool(meta.get("explicit_record"))


def being_written(session_dir: Path) -> bool:
    """Some process still has this session's ``events.jsonl`` open for writing: it is being recorded
    right now - by this app, by another instance, or by a tool. Such a session is never digested,
    pruned or discarded (a digest of a half-written session would mark it as learned for good). The
    recorder opens the file once and holds it until the session ends, and a process that dies lets go
    of it, so this needs no lock file and survives crashes. Windows only (the app is)."""
    if sys.platform != "win32":
        return False
    import ctypes
    from ctypes import wintypes

    path = session_dir / "events.jsonl"
    if not path.exists():
        return False
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    create = kernel32.CreateFileW
    create.restype = wintypes.HANDLE
    create.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        ctypes.c_void_p,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    # GENERIC_READ, sharing with other readers only: refused exactly when a writer holds the file.
    handle = create(str(path), 0x80000000, 0x00000001, None, 3, 0, None)
    if handle is None or handle == wintypes.HANDLE(-1).value:
        return ctypes.get_last_error() == 32  # ERROR_SHARING_VIOLATION
    kernel32.CloseHandle(handle)
    return False


def _is_current(prev: dict[str, Any] | None, ln: Learner, stamp: str | None = None) -> bool:
    """Evidence written by this learner version - or by a NEWER one: an older build that shares the
    knowledge folder (a dev checkout next to the installed app) must never re-extract downwards, or the
    two builds overwrite each other's evidence for ever. A learner with an input stamp is current only
    for the input it was extracted from (``input_stamp``)."""
    if prev is None:
        return False
    version = prev.get("version")
    if not (isinstance(version, int) and version >= ln.version):
        return False
    return stamp is None or str(prev.get("stamp", "")) == stamp


def input_stamp(ln: Learner, store: KnowledgeStore, session_id: str) -> str | None:
    """Optional learner hook ``input_stamp(store, session_id) -> str``: a fingerprint of what the learner reads
    besides the session and its upstream evidence - the player's moved generators on the Routes page
    (``leg_review``). When it changes, just that learner is due again, for just that session; no other learner
    and no version bump is involved. "" = this session gives the learner nothing to do: a session it never
    extracted is not pending for it (a new learner of this kind costs the owner no digest of old sessions)."""
    fn = getattr(ln, "input_stamp", None)
    if fn is None:
        return None
    try:
        return str(fn(store, session_id))
    except Exception:
        log.exception("input stamp of %s failed on %s", ln.name, session_id)
        return None


def _nothing_to_do(
    ln: Learner, stamp: str | None, prev: dict[str, Any] | None, store: KnowledgeStore, sid: str
) -> bool:
    return stamp == "" and prev is None and not store.has_evidence(ln.name, sid)


def _record(ln: Learner, items: int, stamp: str | None) -> dict[str, Any]:
    rec: dict[str, Any] = {"version": ln.version, "items": items}
    if stamp is not None:
        rec["stamp"] = stamp
    return rec


@dataclass
class PassView:
    """What one pass over the recordings folder reads ONCE instead of once per session: the ledger, the rejected trials,
    and which sessions each learner has an evidence document for (``needs_digest`` used to read the ledger and
    ``rejected.json`` for every session at every poll of the app: 81 + 79 reads, about 0.2 s holding the interpreter,
    twice every 5 s - measured on the owner's 80 sessions, docs/research/2026-12-17/core.md)."""

    ledger: dict[str, Any]
    gone: frozenset[str]
    evidence: dict[str, frozenset[str]]

    @classmethod
    def read(cls, store: KnowledgeStore, learners: list[Learner]) -> PassView:
        # THE ORDER IS THE SAFETY: the ledger first, the evidence listing after it. A digest adds evidence to the disk
        # before the ledger says so and takes the ledger's word back before the disk's, so a view read in this order
        # can only make a session look MORE pending than it is - never digested when it is not (review of M20).
        ledger = store.ledger()
        gone = rejected.keys(store)
        return cls(ledger, gone, cls.read_evidence(store, learners))

    @staticmethod
    def read_evidence(store: KnowledgeStore, learners: list[Learner]) -> dict[str, frozenset[str]]:
        evidence = {}
        for ln in learners:
            try:
                names = os.listdir(store.root / "evidence" / ln.name)
            except OSError:
                names = []
            evidence[ln.name] = frozenset(n[:-5] for n in names if n.endswith(".json"))
        return evidence

    def has_evidence(self, store: KnowledgeStore, learner: str, sid: str) -> bool:
        names = self.evidence.get(learner)
        return sid in names if names is not None else store.has_evidence(learner, sid)


def needs_digest(
    session_dir: Path,
    store: KnowledgeStore,
    learners: list[Learner],
    *,
    stamps: bool = True,
    view: PassView | None = None,
) -> bool:
    """``stamps=False``: leave learners with an input stamp out (the service asks after a digest whether a
    learner can NEVER run on the session; a changed stamp means the player changed something meanwhile).
    ``view``: the ledger, the rejections and the evidence listing as read once for a whole pass (``PassView``)."""
    if forgetting(store, session_dir.name):
        return False  # on its way out (``forget_session``): never digested again
    entry = (view.ledger if view is not None else store.ledger())["sessions"].get(session_dir.name)
    if entry is None:
        return True
    done = entry.get("learners", {})
    media = _has_media(session_dir)
    if "audio_game_only" not in entry and any(getattr(ln, "game_audio_only", False) for ln in learners):
        return True  # digested before sound was vetted: one more (cheap) pass purges what must go
    # The player rejected it: nothing new is learned from it - but what can only be taken from the video is still taken
    # before that goes (it goes first), or "use again" would come back without it.
    unwanted = rejected.whole(store, session_dir.name, view.gone if view is not None else None)

    def has(learner: str) -> bool:
        return (
            view.has_evidence(store, learner, session_dir.name)
            if view is not None
            else store.has_evidence(learner, session_dir.name)
        )

    for ln in learners:
        if unwanted and not ln.needs_media:
            continue
        stamp = input_stamp(ln, store, session_dir.name)
        if stamp is not None and (not stamps or (stamp == "" and done.get(ln.name) is None and not has(ln.name))):
            continue  # (``_nothing_to_do``)
        # On record as done but with no evidence on disk is NOT done: a build before review 6 could leave
        # that behind when its worker was ended inside a re-extraction. The digest redoes such a learner
        # (``stored is None``); this makes the session pending so that it gets the chance.
        if not _is_current(done.get(ln.name), ln, stamp) or not has(ln.name):
            if ln.needs_media and not media:
                continue  # cannot improve on what we have
            return True
    return False


def pending_sessions(
    store: KnowledgeStore, learners: list[Learner] | None = None, root: Path | None = None
) -> list[Path]:
    """Recorded sessions that still have something to teach the current learners: the ones no digest has finished yet
    first (the trials just played), then the ones a new or changed learner wants to see again; oldest first within."""
    learners = learners if learners is not None else default_learners()
    root = root or recordings_dir()
    out = []
    view = PassView.read(store, learners)
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if not has_events(d):
            continue
        if needs_digest(d, store, learners, view=view) and not being_written(d):
            out.append(d)
    known = view.ledger["sessions"]
    return sorted(out, key=lambda d: (d.name in known, d.name))


def digest_session(
    session_dir: Path,
    store: KnowledgeStore | None = None,
    learners: list[Learner] | None = None,
    *,
    force: bool = False,
    should_stop: Callable[[], bool] | None = None,
    wait: Callable[[], None] | None = None,
    defer_heavy: bool = False,
) -> DigestReport:
    """Extract this session's evidence with every learner that has not seen it at its current version,
    then re-aggregate the affected knowledge sections and record metrics.

    ``defer_heavy``: more sessions are queued - a HEAVY section (its last aggregate took more than
    ``HEAVY_AGGREGATE_S``, see ``deferred_sections``) stays owed in the ledger (``aggregate_pending``) and is
    rebuilt once, by the digest that runs when the queue is empty (or by ``finish_aggregates``). Sections the
    live app needs for the next trial are cheap and still follow every session.

    ``wait`` blocks while a trial is loading or running (the worker process pauses, see
    learning/worker.py); ``should_stop`` ends the digest for good. A digest that was stopped does NOT
    aggregate: the sections it touched are noted in the ledger (``aggregate_pending``) and rebuilt by the
    next digest - an interrupted digest used to aggregate anyway, straight through the trial that had
    interrupted it (2026-11-10)."""
    t0 = time.perf_counter()
    store = store or KnowledgeStore()
    learners = ordered(learners if learners is not None else default_learners())
    session = SessionData(session_dir)
    report = DigestReport(session=session.id)
    if forgetting(store, session.id):
        report.skipped["*"] = "forgotten"  # ``forget_session`` is taking it out: nothing may be added back
        return report
    ledger = store.ledger()
    entry = ledger["sessions"].setdefault(session.id, {"learners": {}})
    entry.update(
        {
            "duration_s": round(session.duration_s, 1),
            "learn": bool(session.meta.get("learn")),
            "app_version": session.meta.get("app_version"),
            "started_unix": session.meta.get("started_unix"),
        }
    )
    media = _has_media(session_dir)
    session_evidence: dict[str, list[dict[str, Any]]] = {}
    touched: list[Learner] = []
    changed: set[str] = set()  # learners whose evidence for this session was re-extracted in this run
    # Sound may only be learned from - or kept as evidence of - when it is provably the game's own
    # (docs/FAIR_PLAY.md). events.jsonl outlives the media, so this can be judged for old sessions too.
    game_audio = session.audio_game_only
    entry["audio_game_only"] = game_audio
    try:
        for ln in learners:
            if wait is not None:
                wait()
            if should_stop is not None and should_stop():
                report.skipped[ln.name] = "interrupted"
                continue
            # (read BEFORE the extraction: an input changed while it runs leaves the session pending)
            stamp = input_stamp(ln, store, session.id)
            if _nothing_to_do(ln, stamp, entry["learners"].get(ln.name), store, session.id):
                session_evidence[ln.name] = []
                continue
            if getattr(ln, "game_audio_only", False) and not game_audio:
                had = store.evidence_doc(ln.name, session.id)
                had_v = had.get("version") if had is not None else None
                # (an evidence document of a NEWER build is not rewritten downwards, only emptied)
                purge = had is None or bool(had.get("items")) or not isinstance(had_v, int) or had_v < ln.version
                if purge or (entry["learners"].get(ln.name) or {}).get("items"):
                    # Its section was (or may have been) built with this session's sound: it is owed a
                    # rebuild without it. The ledger FIRST - off the record and owing - and only then the
                    # purge: a digest ended in between leaves the session pending and the section owed,
                    # never knowledge from sound that is not the game's with nothing left to remove it
                    # (review 6b; docs/FAIR_PLAY.md).
                    touched.append(ln)
                    changed.add(ln.name)
                    entry["learners"].pop(ln.name, None)
                    _owe(ledger, learners, touched)
                    # ... and that rebuild is never deferred, also by a later digest if this one ends first
                    ledger["purge_pending"] = sorted(set(ledger.get("purge_pending", [])) | {ln.name})
                    store.write_ledger(ledger)
                if purge:
                    store.clear_evidence(ln.name, session.id)  # snippets included
                    store.write_evidence(ln.name, session.id, ln.version, [])
                if not _is_current(entry["learners"].get(ln.name), ln, stamp):
                    # ALWAYS on record, also when the (empty) evidence was already there: otherwise the
                    # session stays pending for ever (review 6: a worker process every five seconds).
                    entry["learners"][ln.name] = _record(ln, 0, stamp)
                    store.write_ledger(ledger)
                session_evidence[ln.name] = []
                report.skipped[ln.name] = "sound is not provably the game's own"
                continue
            current = _is_current(entry["learners"].get(ln.name), ln, stamp)
            stored = store.evidence_doc(ln.name, session.id)
            # Better evidence upstream (a re-extracted timeline) makes what was derived from it stale:
            # the learners built on it re-extract too, even at an unchanged version.
            stale = bool((set(ln.requires) | set(getattr(ln, "uses", ()))) & changed)
            if current and not force and stored is not None and not stale:
                session_evidence[ln.name] = stored.get("items", [])
                continue
            if ln.needs_media and not media:
                report.skipped[ln.name] = "media already pruned"
                # Its dependents still run - on what was stored, or on nothing (a session recorded
                # without picture): otherwise they would be skipped forever and the session would
                # stay pending and be re-digested on every poll.
                session_evidence[ln.name] = stored.get("items", []) if stored is not None else []
                continue
            missing = [r for r in ln.requires if r not in session_evidence]
            if missing:
                report.skipped[ln.name] = f"needs {', '.join(missing)}"
                continue
            if entry["learners"].pop(ln.name, None) is not None:
                # It is being redone: until its new evidence is written it is NOT done. Otherwise a digest
                # ended inside this extraction leaves "current" in the ledger and no evidence on disk -
                # the session is never pending again and its media is pruned (review 6).
                if stamp is not None:
                    # Its input may have gone for good (every moved generator put back): then the session is
                    # not pending without a record, so the section must be owed from here on (review 12).
                    _owe(ledger, learners, [ln])
                store.write_ledger(ledger)
            store.clear_evidence(ln.name, session.id)
            ctx = LearnerContext(
                store,
                session_evidence,
                store.evidence_dir(ln.name, session.id),
                should_stop=should_stop or (lambda: False),
                wait=wait or (lambda: None),
            )
            try:
                items = ln.extract(session, ctx)
            except DigestInterrupted:
                # Yielded to a trial: forget the half-done work; the ledger keeps this learner pending.
                store.clear_evidence(ln.name, session.id)
                entry["learners"].pop(ln.name, None)
                report.skipped[ln.name] = "interrupted"
                continue
            except Exception as exc:  # one learner failing must not lose the others
                log.exception("learner %s failed on session %s", ln.name, session.id)
                report.errors[ln.name] = f"{type(exc).__name__}: {exc}"
                continue
            store.write_evidence(ln.name, session.id, ln.version, items)
            session_evidence[ln.name] = items
            entry["learners"][ln.name] = _record(ln, len(items), stamp)
            # Everything built on the evidence that was just replaced is no longer done - in the SAME
            # ledger write. This run redoes it next (``stale``), but a digest that is stopped or ended
            # here used to leave the dependents "current" on the old upstream for good (review 6b).
            deps = _dependents(learners, ln.name)
            # one with an input stamp may have nothing to do any more: then only the note says its section is old
            touched += [d for d in learners if d.name in deps and hasattr(d, "input_stamp")
                        and entry["learners"].get(d.name) is not None and d not in touched]  # fmt: skip
            for dep in deps:
                entry["learners"].pop(dep, None)
            report.extracted[ln.name] = len(items)
            touched.append(ln)
            changed.add(ln.name)
            # Written down at once, with the section it leaves owing: a digest that is ended here (the
            # app closes while the worker is deep in the next learner) keeps this learner's work.
            _owe(ledger, learners, touched)
            store.write_ledger(ledger)
    finally:
        session.close()
    entry["digested_unix"] = time.time()
    entry["media"] = media
    # What must be rebuilt is written down BEFORE it is rebuilt: a digest that is stopped (or killed)
    # half-way leaves the note behind and the next one finishes the job.
    owed = _owe(ledger, learners, touched)
    store.write_ledger(ledger)
    due = [ln for ln in learners if ln.name in owed]
    # A purge is never deferred: a section that may still hold sound that is not the game's must not stay live
    # until the queue empties (review 18; docs/FAIR_PLAY.md) - nor one an ended digest left owing.
    purges = set(ledger.get("purge_pending", []))
    later = deferred_sections(store, learners, due, rebuild_now=purges) if defer_heavy else set()
    now = [ln for ln in due if ln.name not in later]
    report.gains, report.metrics, left, report.failed_aggregates = _aggregate(
        store, now, should_stop=should_stop, wait=wait
    )
    # still owed: what a stop left, and what waits for the end of the queue (in the ledger all along)
    _note_aggregates(
        store,
        [ln.name for ln in due if ln.name in later or ln.name in left],
        failed=report.failed_aggregates,
        rebuilt=[ln.name for ln in now if ln.name not in left and ln.name not in report.failed_aggregates],
        fresh=[ln.name for ln in touched],
    )
    if left:
        report.skipped["aggregate"] = "interrupted"
    elif later:
        report.skipped["aggregate"] = "deferred until the queue is empty: " + ", ".join(sorted(later))
    report.seconds = time.perf_counter() - t0
    if report.metrics or report.extracted:
        store.append_metrics(
            {"session": session.id, "extracted": report.extracted, "metrics": report.metrics, "gains": report.gains}
        )
    return report


def _placed_rev_strict(store: KnowledgeStore) -> int | None:
    """The placement counter, or None when it cannot be read this instant: then no number is stamped (a 0 stamped for a
    counter that is really higher would read as owed for ever after - or, worse, as current when it is 0 again)."""
    try:
        return labels_mod.placed_rev(store, strict=True)
    except OSError:
        return None


def _aggregate(
    store: KnowledgeStore,
    learners: list[Learner],
    *,
    should_stop: Callable[[], bool] | None = None,
    wait: Callable[[], None] | None = None,
) -> tuple[list[str], dict[str, dict[str, float]], list[str], dict[str, str]]:
    """Rebuild these sections from all their evidence. Returns (gains, metrics, names NOT rebuilt because
    the digest was stopped, sections whose aggregate RAISED -> the error). Between two learners - and wherever a
    learner calls ``breathe()`` - the work pauses while a trial runs.

    A section carries the rejections it was built without (``_meta.rejected``): one document says what it holds, so a
    rebuild of one map by the app (``layout_learning.relearn_map``) can say so too without a second file to race on."""
    gains: list[str] = []
    metrics: dict[str, dict[str, float]] = {}
    failed: dict[str, str] = {}
    held = [0.0]  # seconds spent waiting for a trial inside the current aggregate (not its cost)

    def timed_wait() -> None:
        t = time.perf_counter()
        try:
            if wait is not None:
                wait()
        finally:
            held[0] += time.perf_counter() - t

    for i, ln in enumerate(learners):
        if wait is not None:
            wait()
        if should_stop is not None and should_stop():
            return gains, metrics, [x.name for x in learners[i:]], failed
        ctx = LearnerContext(store)
        gone = rejected.keys(store)  # before the evidence: one rejected meanwhile leaves the section owed
        placed = _placed_rev_strict(store) if ln.name in labels_mod.PLACED_READERS else None  # (and placements)
        evidence = store.evidence(ln.name, gone=gone)
        before = ln.describe(store.section(ln.name))
        try:
            held[0] = 0.0
            t0 = time.perf_counter()
            with pausing(timed_wait if wait is not None else None):
                knowledge = ln.aggregate(evidence, ctx)
                knowledge["_meta"] = {
                    "learner": ln.name,
                    "version": ln.version,
                    "sessions": len({e["_session"] for e in evidence}),
                    "items": len(evidence),
                    "built_unix": time.time(),
                    # what this aggregate cost (time held by a trial excluded): decides deferral next time
                    "aggregate_s": round(max(0.0, time.perf_counter() - t0 - held[0]), 2),
                    "rejected": sorted(gone),
                    **({"placed_rev": placed} if placed is not None else {}),
                }
                store.write_section(ln.name, knowledge)
                metrics[ln.name] = ln.evaluate(evidence, knowledge)
        except Exception as exc:
            # NOT noted as built: the section is as old as before and stays owed (``_note_aggregates`` bounds the tries)
            log.exception("learner %s failed to aggregate", ln.name)
            failed[ln.name] = f"{type(exc).__name__}: {exc}"[:300]
            continue
        rejected.note_applied(store, ln.name, gone)  # (for an older build sharing the folder: it reads only the note)
        after = ln.describe(knowledge)
        gains.extend(line for line in after if line not in before)
    return gains, metrics, [], failed


HEAVY_AGGREGATE_S = 10.0  # a section whose last aggregate took longer waits for the end of a queue of sessions


def deferred_sections(
    store: KnowledgeStore,
    learners: list[Learner],
    due: list[Learner],
    rebuild_now: set[str] | frozenset[str] = frozenset(),
) -> set[str]:
    """Of the sections ``due`` for a rebuild, those that may wait until no more sessions are queued: the
    heavy ones (last measured ``_meta.aggregate_s`` above ``HEAVY_AGGREGATE_S``; never measured = cheap) and
    whatever is built on one of them (it would otherwise be rebuilt on the old one and not again). Never deferred:
    ``rebuild_now`` (a purge of sound that is not provably the game's) and a learner with ``never_defer`` (other
    learners read its SECTION, not only its evidence - the links above do not see that)."""
    names = {ln.name for ln in due}
    heavy: set[str] = set()
    for ln in due:
        if ln.name in rebuild_now:
            continue
        try:
            meta = store.section(ln.name).get("_meta") or {}
            cost = float(meta.get("aggregate_s") or 0.0)
        except (OSError, ValueError, TypeError, AttributeError):
            cost = 0.0  # unknown: rebuilt now, as before
        if cost > HEAVY_AGGREGATE_S:
            heavy.add(ln.name)
    out = set(heavy)
    for name in heavy:
        out |= _dependents(learners, name) & names
    keep = set(rebuild_now) | {ln.name for ln in learners if getattr(ln, "never_defer", False)}
    return out - keep


def _dependents(learners: list[Learner], name: str) -> set[str]:
    """Every learner that reads ``name``'s evidence, directly or through another learner."""
    out: set[str] = set()
    frontier = {name}
    while frontier:
        frontier = {
            ln.name
            for ln in learners
            if ln.name != name and ln.name not in out and (set(ln.requires) | set(getattr(ln, "uses", ()))) & frontier
        }
        out |= frontier
    return out


def _owe(ledger: dict[str, Any], learners: list[Learner], touched: list[Learner]) -> set[str]:
    """Note in the ledger (not yet written) that the sections of ``touched`` must be rebuilt."""
    owed = {ln.name for ln in touched} | set(ledger.get("aggregate_pending", []))
    ledger["aggregate_pending"] = [ln.name for ln in learners if ln.name in owed]
    return owed


MAX_AGGREGATE_TRIES = 3  # an aggregate that raises is tried again with the next digests, this often in all


def aggregate_failures(store: KnowledgeStore, ledger: dict[str, Any] | None = None) -> dict[str, dict[str, Any]]:
    """Sections whose last rebuild RAISED: ``{name: {"tries", "error", "unix"}}`` (the Learning status says so)."""
    doc = (ledger if ledger is not None else store.ledger()).get("aggregate_failed")
    return {str(k): v for k, v in doc.items() if isinstance(v, dict)} if isinstance(doc, dict) else {}


def aggregates_owed(store: KnowledgeStore) -> list[str]:
    """Sections whose evidence changed in a digest that was stopped before it could rebuild them (or whose rebuild
    raised, fewer than ``MAX_AGGREGATE_TRIES`` times), those that still hold a trial the player rejected (or miss
    one they took back), and those that miss a placement (``labels.placed_owed``) - but not one whose rebuild has
    failed as often as it may: it waits for new evidence."""
    ledger = store.ledger()
    owed = ledger.get("aggregate_pending", [])
    names = [str(n) for n in owed] if isinstance(owed, list) else []
    fails = aggregate_failures(store, ledger)
    given_up = {n for n, f in fails.items() if int(f.get("tries", 0)) >= MAX_AGGREGATE_TRIES}
    out = names + [n for n in rejected.owed(store) if n not in names and n not in given_up]
    return out + [n for n in labels_mod.placed_owed(store) if n not in out and n not in given_up]


def _note_aggregates(
    store: KnowledgeStore,
    names: list[str],
    *,
    failed: dict[str, str] | None = None,
    rebuilt: list[str] | tuple[str, ...] = (),
    fresh: list[str] | tuple[str, ...] = (),
) -> None:
    """``names`` are still owed (after their sections were written: to ADD, the disk first). A purge whose
    section was rebuilt is no longer pending.

    ``failed``: aggregates that RAISED. Such a section is as old as before: it stays owed - and is tried again by the
    next digest - until it has failed ``MAX_AGGREGATE_TRIES`` times; then it waits for new evidence (``fresh``:
    learners that extracted something in this digest start counting again). It used to be noted as done, and the
    section stayed wrong until a new session touched the learner. ``rebuilt`` ends a failure record."""
    ledger = store.ledger()
    changed = False
    fails = aggregate_failures(store, ledger)
    before = dict(fails)
    for name in (*rebuilt, *fresh):
        fails.pop(name, None)
    names = list(names)
    for name, error in (failed or {}).items():
        tries = int(before.get(name, {}).get("tries", 0)) + 1 if name not in fresh else 1
        fails[name] = {"tries": tries, "error": error, "unix": round(time.time(), 1)}
        if tries < MAX_AGGREGATE_TRIES and name not in names:
            names.append(name)
        elif tries >= MAX_AGGREGATE_TRIES:
            log.warning("the %s section failed to rebuild %d times: it waits for new evidence", name, tries)
    if fails != before:
        if fails:
            ledger["aggregate_failed"] = fails
        else:
            del ledger["aggregate_failed"]
        changed = True
    if names:
        if ledger.get("aggregate_pending") != names:
            ledger["aggregate_pending"] = names
            changed = True
    elif "aggregate_pending" in ledger:
        del ledger["aggregate_pending"]
        changed = True
    purges = ledger.get("purge_pending", [])
    still = [n for n in purges if n in names]
    if still != purges:
        if still:
            ledger["purge_pending"] = still
        else:
            del ledger["purge_pending"]
        changed = True
    if changed:
        store.write_ledger(ledger)


def finish_aggregates(
    store: KnowledgeStore | None = None,
    learners: list[Learner] | None = None,
    *,
    should_stop: Callable[[], bool] | None = None,
    wait: Callable[[], None] | None = None,
) -> DigestReport:
    """Rebuild the sections an earlier, stopped digest left owing (no session involved)."""
    t0 = time.perf_counter()
    store = store or KnowledgeStore()
    learners = ordered(learners if learners is not None else default_learners())
    owed = set(aggregates_owed(store))
    report = DigestReport(session="")
    now = [ln for ln in learners if ln.name in owed]
    report.gains, report.metrics, left, report.failed_aggregates = _aggregate(
        store, now, should_stop=should_stop, wait=wait
    )
    # a section nobody provides any more (a learner was removed) is not owed for ever
    _note_aggregates(
        store,
        left,
        failed=report.failed_aggregates,
        rebuilt=[ln.name for ln in now if ln.name not in left and ln.name not in report.failed_aggregates],
    )
    if left:
        report.skipped["aggregate"] = "interrupted"
    if report.metrics:
        store.append_metrics({"session": "", "rebuild": True, "metrics": report.metrics, "gains": report.gains})
    report.seconds = time.perf_counter() - t0
    return report


def rebuild(store: KnowledgeStore | None = None, learners: list[Learner] | None = None) -> dict[str, dict[str, float]]:
    """Re-aggregate every knowledge section from stored evidence (after an algorithm change)."""
    store = store or KnowledgeStore()
    every = ordered(learners if learners is not None else default_learners())
    _gains, metrics, _left, failed = _aggregate(store, every)
    _note_aggregates(store, [], failed=failed, rebuilt=[ln.name for ln in every if ln.name not in failed])
    if metrics:
        store.append_metrics({"session": "", "rebuild": True, "metrics": metrics})
    return metrics


def media_bytes(root: Path | None = None) -> int:
    root = root or recordings_dir()
    return sum(p.stat().st_size for p in root.glob("*/*") if p.suffix in MEDIA_SUFFIXES)


def kept_bytes(store: KnowledgeStore, root: Path | None = None) -> int:
    """The EXTRACTED data: what stays when a video goes - the evidence (small pictures and sound snippets included) and
    the sessions' events and indexes. It has its own limit (``learn.keep_extracted_gb``), beside the video's."""
    root = root or recordings_dir()

    def walk(folder: Path, skip: tuple[str, ...]) -> int:  # scandir: the size comes with the listing (Windows)
        total = 0
        try:
            with os.scandir(folder) as entries:
                for e in entries:
                    try:
                        if e.is_dir(follow_symlinks=False):
                            total += walk(Path(e.path), skip)
                        elif not e.name.endswith(skip):
                            total += e.stat(follow_symlinks=False).st_size
                    except OSError:  # replaced or tidied away meanwhile
                        continue
        except OSError:
            return total
        return total

    return walk(store.root, ()) + walk(root, (*MEDIA_SUFFIXES, PRUNING_SUFFIX))


def _waits_for_the_player(session: str, store: KnowledgeStore) -> bool:
    """A trial was played and no route of the session is placed yet: its video is what the player places it by."""
    doc = store.evidence_doc("trial_timeline", session)
    items = doc.get("items", []) if doc is not None else []
    if not any(isinstance(i, dict) and i.get("kind") == "trial" for i in items):
        return False
    return not any(i.get("kind") == "alignment" for i in manual_labels(store, session))


def prune_order(sessions: list[Path], store: KnowledgeStore) -> list[Path]:
    """Whose video goes first: the ones the player rejected, then sessions with nothing left for the
    player to do (placed, or no trial in them), then the ones still waiting to be placed, the ``NEWEST_KEPT`` newest
    last; the oldest first within each."""
    newest = {d.name for d in sessions[-NEWEST_KEPT:]}
    gone = rejected.keys(store)

    def rank(name: str) -> int:
        if rejected.whole(store, name, gone):
            return 0
        return 3 if name in newest else 2 if _waits_for_the_player(name, store) else 1

    return sorted(sessions, key=lambda d: (rank(d.name), d.name))


def _sweep_thinned(store: KnowledgeStore, learner: str) -> None:
    """Picture files that were thinned on paper while somebody held them open (or the app ended in between)."""
    for f in (store.root / "evidence" / learner).glob("*/*.zip"):
        doc = store.evidence_doc(learner, f.parent.name)
        items = doc.get("items", []) if doc is not None else []
        named = any(i.get("file") == f.name for i in items)
        if not named and any(i.get("why") == "thinned" for i in items):
            try:
                f.unlink(missing_ok=True)
            except OSError:
                log.info("pictures of %s are still in use", f.parent.name)


def thin_pictures(store: KnowledgeStore, keep_gb: float, root: Path | None = None) -> list[str]:
    """Bring the extracted data under ``keep_gb`` by dropping picture sets - the only large part that repeats itself:
    those of rejected trials first, then always the oldest set of the map that has most of them (a set with a picture
    the player named as a building last), never below ``MIN_PICTURE_SETS`` per map. Numbers, routes, labels and
    knowledge are never touched, so with few trials per map the total may stay above the limit (logged).
    Returns the files dropped (``<session>/<file>``)."""
    from . import sights
    from .learners.trial_pictures import NAME

    _sweep_thinned(store, NAME)
    over = kept_bytes(store, root) - int(keep_gb * 1e9)
    if over <= 0:
        return []
    sets: dict[str, list[tuple[str, str, int]]] = {}
    unwanted: list[tuple[str, str, int]] = []
    sieve = rejected.Sieve(store)
    # sets with a picture the player said shows the main building or the shack (learning/sights.py) go last
    worth = sights.building_trials(store)
    named: set[tuple[str, str]] = set()
    for e in store.evidence(NAME, rejected=True):
        if e.get("file"):
            entry = (str(e["_session"]), str(e["file"]), int(e.get("bytes", 0)))
            if sieve.drops(entry[0], e):
                unwanted.append(entry)
                continue
            if (entry[0], int(e.get("trial", -1))) in worth:
                named.add(entry[:2])
            sets.setdefault(str(e.get("map_id") or ""), []).append(entry)
    for s in sets.values():
        s.sort(key=lambda entry: (entry[:2] in named, entry))
    dropped: list[str] = []
    while over > 0 and (unwanted or sets):
        if unwanted:
            session, name, size = unwanted.pop(0)
        else:
            most = max(sets, key=lambda m: (len(sets[m]), m))
            if len(sets[most]) <= MIN_PICTURE_SETS:
                log.warning("extracted data is %.1f GB over its limit: nothing left that may be thinned", over / 1e9)
                break
            session, name, size = sets[most].pop(0)
        doc = store.evidence_doc(NAME, session)
        if doc is None:
            continue
        # the note first, then the file: evidence never names pictures that are not there
        items = [{**i, "file": "", "n": 0, "bytes": 0, "why": "thinned"} if i.get("file") == name else i
                 for i in doc.get("items", [])]  # fmt: skip
        store.write_evidence(NAME, session, int(doc.get("version", 1)), items)
        try:
            (store.evidence_dir(NAME, session) / name).unlink(missing_ok=True)
        except OSError:
            log.info("pictures of %s are in use: they go next time", session)
            over -= size  # (as good as gone: another set must not pay for it)
            continue
        over -= size
        dropped.append(f"{session}/{name}")
    return dropped


def _finish_prune(d: Path) -> None:
    """A prune that was ENDED half way (the worker can end at any line). Media files still under their own
    name = it was still renaming: put the others back, the session is whole again. None left = all had
    moved and the deleting had begun: finish that."""
    aside = list(d.glob("*" + PRUNING_SUFFIX))
    if not aside:
        return
    renaming = any(p.suffix in MEDIA_SUFFIXES for p in d.glob("*"))
    for p in aside:
        try:
            if renaming:
                p.rename(p.with_name(p.name.removesuffix(PRUNING_SUFFIX)))
            else:
                p.unlink(missing_ok=True)
        except OSError:
            log.info("left-over %s is still in use", p.name)


def _mark_sessions(store: KnowledgeStore, marks: dict[str, dict[str, Any]]) -> list[str]:
    """Write only these keys of these sessions' ledger entries, into a ledger read NOW (not the copy read seconds
    earlier). An entry that vanished meanwhile (``forget_session`` took the session out) is skipped, never made again:
    nothing here inserts a session key. Returns the sessions marked. (Review of m21, S-A: a housekeeping pass that
    wrote back its old copy put a forgotten session and the old ``aggregate_pending`` back.)"""
    if not marks:
        return []
    led = store.ledger()
    done = [sid for sid in marks if isinstance(led["sessions"].get(sid), dict)]
    for sid in done:
        led["sessions"][sid].update(marks[sid])
    if done:
        store.write_ledger(led)
    return done


def prune_media(
    store: KnowledgeStore,
    keep_gb: float,
    learners: list[Learner] | None = None,
    root: Path | None = None,
    *,
    protect: tuple[str, ...] = (),
) -> list[str]:
    """Delete raw video/audio of fully digested sessions (``prune_order``: placed ones first, then oldest
    first) until the total is under ``keep_gb``. Events and evidence stay - the small pictures of every
    trial among them (learners/trial_pictures.py). Returns the session ids that were pruned.

    ``keep_gb`` is for video and sound alone; what was extracted has its own limit (``thin_pictures``).

    Hard ceiling: media a learner has not seen is normally never deleted - but a session whose digest
    keeps failing must not be able to fill the disk. Above ``HARD_CEILING_FACTOR x keep_gb`` the oldest
    sessions go regardless (logged), still never a protected (currently recording) one."""
    learners = learners if learners is not None else default_learners()
    root = root or recordings_dir()
    budget = int(keep_gb * 1e9)
    # Kept sessions are the player's own business: they neither count against the budget nor are pruned.
    sessions = sorted(p for p in root.iterdir() if p.is_dir() and not _kept(p))
    for d in sessions:
        _finish_prune(d)
    total = sum(p.stat().st_size for d in sessions for p in d.glob("*") if p.suffix in MEDIA_SUFFIXES)
    pruned: list[str] = []
    if total <= budget:
        return pruned
    ledger = store.ledger()
    view = PassView(ledger, rejected.keys(store), PassView.read_evidence(store, learners))

    def drop(d: Path) -> int:
        """Delete a session's media - ALL of it or none. A file somebody holds open (the Routes page
        playing it back: the decoder does not share delete) cannot go, and a session left with one
        segment and no sound would look like media to a later re-extraction (a full timeline replaced
        by a fragment's - review 10b). So every file is first RENAMED aside (a rename needs the same
        access as a delete and can be undone); only when all of them moved are they deleted. A session
        that stays is not marked; the next digest tries again."""
        files = [p for p in d.glob("*") if p.suffix in MEDIA_SUFFIXES]
        moved: list[tuple[Path, Path]] = []
        try:
            for p in files:
                aside = p.with_name(p.name + PRUNING_SUFFIX)
                p.rename(aside)
                moved.append((p, aside))
        except OSError:
            log.info("media of %s is in use - kept for now", d.name)
            for p, aside in reversed(moved):
                try:
                    aside.rename(p)
                except OSError:
                    log.warning("could not put %s back", p.name, exc_info=True)
            return 0
        freed = 0
        for _p, aside in moved:
            try:
                size = aside.stat().st_size
                aside.unlink(missing_ok=True)
                freed += size
            except OSError:  # (it carries the prune suffix: no learner takes it for media; swept next time)
                log.info("could not delete %s yet", aside.name)
        pruned.append(d.name)
        return freed

    order = prune_order([d for d in sessions if _has_media(d)], store)
    try:
        for d in order:
            if total <= budget:
                break
            if (
                d.name in protect
                or not _has_media(d)
                or needs_digest(d, store, learners, view=view)
                or being_written(d)
            ):
                continue  # never delete media a learner has not seen yet
            total -= drop(d)
        # A zero budget means "keep no digested media", not "delete what was never learned from".
        ceiling = int(HARD_CEILING_FACTOR * budget) if budget > 0 else total
        for d in order:
            if total <= ceiling:
                break
            if d.name in protect or d.name in pruned or not _has_media(d) or being_written(d):
                continue
            log.warning("raw media over the hard ceiling: dropping undigested session %s", d.name)
            total -= drop(d)
    finally:  # whatever went IS gone, also when a later session raised; informational (readers ask the disk)
        _mark_sessions(store, {sid: {"media": False} for sid in pruned})
    return pruned


COMPRESS_BUDGET_S = 5.0  # one pass compresses for at most this long (0.2-0.6 s a session); the rest at the next one


def compress_pruned_events(
    store: KnowledgeStore,
    learners: list[Learner] | None = None,
    root: Path | None = None,
    *,
    protect: tuple[str, ...] = (),
    should_stop: Callable[[], bool] | None = None,
    budget_s: float = COMPRESS_BUDGET_S,
) -> tuple[list[str], bool]:
    """Compress the events file of every FINISHED learn session (``recording/events_file.py``): its video and sound are
    gone (pruned), nothing is left to digest, nobody writes it, it is not kept (``keep``) and not recorded on purpose
    (``--record``). Leftovers of a pass that was ended are tidied in every session. Returns (sessions compressed now,
    whether some are left for the next pass: the time budget ran out, or a file was in use)."""
    from ..recording import events_file as ev

    learners = learners if learners is not None else default_learners()
    root = root or recordings_dir()
    t0 = time.perf_counter()
    done: list[str] = []
    more = False
    view: PassView | None = None
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        if (d / ev.TEMP).exists() or ((d / ev.PLAIN).exists() and (d / ev.COMPRESSED).exists()):
            more |= ev.tidy(d) == "busy"  # an ended pass (only ever a finished session's files)
        if not (d / ev.PLAIN).exists() or d.name in protect or _kept(d):
            continue
        if _has_media(d) or any(d.glob("*" + PRUNING_SUFFIX)):
            continue  # (cheap tests first: most sessions still have their video)
        if view is None:
            view = PassView.read(store, learners)
        entry = view.ledger["sessions"].get(d.name)
        if entry is None or not entry.get("learn") or _explicit_record(d):
            continue
        if being_written(d) or needs_digest(d, store, learners, view=view):
            continue
        if (should_stop is not None and should_stop()) or time.perf_counter() - t0 > budget_s:
            more = True
            break
        res = ev.compress_events(d)
        if res.done:
            done.append(d.name)
            log.info("events of %s compressed: %.1f -> %.1f MB", d.name, res.before / 1e6, res.after / 1e6)
        else:
            more |= res.why == "busy"
    return done, more


@dataclass(frozen=True, slots=True)
class EmptySession:
    session: str
    bytes: int  # everything in its folder
    duration_s: float


def _played(session_dir: Path, store: KnowledgeStore) -> bool | None:
    """Was anything played in this session? None while that cannot be judged (the screen timeline has
    not looked at it). Every doubt counts as "played": a trial the detectors missed is exactly the
    recording a developer needs, a menu is worth nothing."""
    sid = session_dir.name
    timeline = store.evidence_doc("trial_timeline", sid)
    sessions = store.evidence_doc("sessions", sid)
    if sessions is None:
        return None
    if timeline is None:
        # No picture was ever stored (the app was open, the game was not): the screen timeline has nothing to look
        # at and never will - the recorded events decide alone. One such folder stayed per start of the app.
        if not _never_had_media(session_dir):
            return None
        timeline = {}
    for item in timeline.get("items", []):
        kind = item.get("kind")
        if kind in _NEUTRAL_KINDS or (kind == "state" and item.get("state") in _MENU_STATES):
            continue
        return True  # a trial, a loading screen, a HUD reading, an interaction, a placed route ...
    if any(item.get("kind") == "trial" for item in sessions.get("items", [])):
        return True  # what the app believed live
    if manual_labels(store, sid):
        return True  # a person labelled it
    keys = 0
    try:
        with open_events(session_dir, "b") as f:
            for line in f:
                if b'"type":"User' in line or b'"type": "User' in line:
                    return True  # a mark, a manual Start, a placed fix: the player did something
                if b'"type":"KeyEvent"' in line or b'"type": "KeyEvent"' in line:
                    keys += 1
                    if keys >= MIN_PLAY_KEY_EVENTS:
                        return True  # walking without a detected trial: keep it, a detector is blind
    except OSError:
        return None
    return False


def empty_sessions(
    store: KnowledgeStore,
    learners: list[Learner] | None = None,
    root: Path | None = None,
    *,
    protect: tuple[str, ...] = (),
) -> list[EmptySession]:
    """Fully digested LEARN sessions in which nothing was played: no trial on the screen timeline, none
    in the recorded match states, no mark, no manual label, next to no key presses. Typically the game
    sat in a menu while learn mode was on. Sessions being recorded (``protect``, or any session whose
    event file a process still writes), not digested yet, recorded on purpose with ``--record`` (no
    ``learn`` flag, or ``explicit_record`` in the meta), or holding a ``keep`` file never qualify."""
    learners = learners if learners is not None else default_learners()
    root = root or recordings_dir()
    view = PassView.read(store, learners)
    ledger = view.ledger["sessions"]
    out: list[EmptySession] = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()):
        entry = ledger.get(d.name)
        if d.name in protect or _kept(d) or entry is None or not entry.get("learn"):
            continue
        if _explicit_record(d):
            continue  # --record with learn mode on: still recorded on purpose
        if not has_events(d) or needs_digest(d, store, learners, view=view) or being_written(d):
            continue
        if _played(d, store) is not False:
            continue
        size = sum(p.stat().st_size for p in d.glob("*") if p.is_file())
        out.append(EmptySession(d.name, size, float(entry.get("duration_s") or 0.0)))
    return out


def discard_empty_sessions(
    store: KnowledgeStore,
    learners: list[Learner] | None = None,
    root: Path | None = None,
    *,
    protect: tuple[str, ...] = (),
) -> list[EmptySession]:
    """Delete the folders of ``empty_sessions()`` (picture, sound and events). Their evidence and
    ledger entry stay, marked ``discarded``, so the knowledge base still knows they happened."""
    root = root or recordings_dir()
    found = empty_sessions(store, learners, root, protect=protect)
    if not found:
        return found
    gone: list[EmptySession] = []
    for s in found:
        try:
            shutil.rmtree(root / s.session)
        except OSError:
            log.warning("could not remove the empty session %s", s.session, exc_info=True)
            continue
        gone.append(s)
        log.info(
            "removed session %s: nothing was played in it (%.0f MB, %.0f min)",
            s.session,
            s.bytes / 1e6,
            s.duration_s / 60,
        )
    # only the keys changed, into the ledger as it is NOW: a session forgotten meanwhile stays forgotten
    _mark_sessions(store, {s.session: {"media": False, "discarded": "nothing was played"} for s in gone})
    return gone


# --------------------------------------------------------------------------- forgetting one session
FORGET_DIR = "forget"  # in the knowledge folder: one note per session on its way out (what it fed, to owe again)
BUSY = "busy"  # a skip reason: the knowledge folder was held (``lock.knowledge_lock``) - nothing done, no failure
# A session id is a plain folder name, never a path: the recorder writes ``YYYY-MM-DD_HHMMSS``, tests use plain names.
# No dot, no separator, no space, nothing a path could resolve away ("..", "name." and "name " are the same folder as
# "" or "name" to Windows) - review of m21: ``forget ..`` deleted the whole user folder.
SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}")


_DEVICE_NAMES = frozenset({"CON", "PRN", "AUX", "NUL"} | {f"{d}{i}" for d in ("COM", "LPT") for i in range(10)})


def valid_session_id(session: object) -> bool:
    """A plain folder name (``SESSION_ID``) that is no Windows device name (``NUL`` is no folder)."""
    return (
        isinstance(session, str) and SESSION_ID.fullmatch(session) is not None and session.upper() not in _DEVICE_NAMES
    )


class UnsafePathError(ValueError):
    """A path about to be deleted is not a direct child of the folder it must lie in."""


def _remove(path: Path, parent: Path, session: str) -> None:
    """Delete ``path`` - only if it lies DIRECTLY in ``parent`` (resolved: links and junctions followed), is not
    ``parent`` itself, and is named for ``session`` (``<session>``, ``<session>.json``, ``<session>.<rest>``).
    Checked right before every delete, not once."""
    rp, pp = path.resolve(), parent.resolve()
    named = rp.name == session or rp.name.startswith(f"{session}.")
    if not valid_session_id(session) or rp.parent != pp or rp == pp or path.parent.resolve() != pp or not named:
        raise UnsafePathError(f"{path} is not a file of {session!r} directly in {parent}")
    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def _forget_note(store: KnowledgeStore, session: str) -> Path:
    return store.root / FORGET_DIR / f"{session}.json"


def forgetting(store: KnowledgeStore, session: str) -> bool:
    """Is ``forget_session`` taking this session out (begun, perhaps ended half-way)? Then nothing digests it."""
    return valid_session_id(session) and _forget_note(store, session).exists()


def forgetting_sessions(store: KnowledgeStore) -> list[str]:
    """Sessions part-way out of a forget (it was ended, or a file was in use): ``tools/learn.py status`` lists them."""
    d = store.root / FORGET_DIR
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.glob("*.json") if valid_session_id(p.stem))


@dataclass
class Forgotten:
    session: str
    done: bool
    # "" = done; "not a session id", "unknown" (nothing of it is known: nothing touched), "dry run", "being written",
    # "a digest runs" (the knowledge folder is held), "busy" (a file in use: call again), "unsafe path"
    why: str = ""
    owed: list[str] = field(default_factory=list)  # sections it fed, owed a rebuild
    removed: list[str] = field(default_factory=list)  # what went (or, with apply=False, would go)
    own_files: int = 0  # of those: the player's own labels / placements of the session (files)
    own_rejections: int = 0  # ... and their rejections of its trials


def _session_files(store: KnowledgeStore, session: str) -> list[tuple[Path, Path]]:
    """(path, the folder it must lie directly in) of everything of one session in the knowledge folder: evidence
    documents and sidecar folders of every learner (also learners no longer registered), and its labels."""
    out: list[tuple[Path, Path]] = []
    ev = store.root / "evidence"
    if ev.is_dir():
        for d in sorted(p for p in ev.iterdir() if p.is_dir()):
            out += [(p, d) for p in (d / f"{session}.json", d / session) if p.exists()]
    labels = store.root / "labels"
    if labels.is_dir():
        out += [
            (p, labels)
            for p in sorted(labels.iterdir())
            if p.is_file() and (p.name == f"{session}.json" or p.name.startswith(f"{session}."))
        ]
    return out


def _fed(store: KnowledgeStore, session: str, ledger: dict[str, Any]) -> set[str]:
    entry = ledger["sessions"].get(session) or {}
    names = set((entry.get("learners") or {}).keys())
    ev = store.root / "evidence"
    if ev.is_dir():
        names |= {d.name for d in ev.iterdir() if (d / f"{session}.json").exists()}
    return names


def forget_session(
    store: KnowledgeStore,
    session: str,
    root: Path | None = None,
    *,
    learners: list[Learner] | None = None,
    control: Path | None = None,
    apply: bool = True,
    _step: Callable[[str], None] = lambda _s: None,
) -> Forgotten:
    """Take ONE session out completely: its ledger entry, its evidence and sidecars, its labels and rejections, and
    its recording folder. The sections it fed are owed a rebuild (the next digest does it).

    ``session`` must be a plain session id (``valid_session_id``), checked before anything is read or written, and
    every path is checked again right before it is deleted (``_remove``). A session nothing is known of is refused
    without a write ("unknown").

    The order is the ledger rule of the digest (to REMOVE: the ledger first, then the disk), with a note first that
    holds what must be owed: ``forget/<session>.json``. While the note exists nothing digests the session
    (``needs_digest``, ``digest_session``), and a call that was ended at any line is finished by the next call.
    Steps: note -> ledger (entry gone, sections owed, one write) -> evidence + labels -> ledger (owed again) ->
    rejections -> recording folder -> note gone.

    ``control``: the worker's control folder. The whole forget HOLDS the knowledge lock there (``lock.knowledge_lock``):
    a worker that starts meanwhile digests nothing and notes nothing (it reports ``busy``); a forget that finds the
    lock held refuses ("a digest runs"). Without ``control`` (tests, in-process) nothing is locked. Refuses a session
    being written. ``apply=False``: says what would go, changes nothing."""
    if not valid_session_id(session):
        return Forgotten(str(session), False, why="not a session id")
    dry = _forget(store, session, root, learners, apply=False, step=_step)
    if not apply or dry.why == "unknown":
        return dry  # (a typo or a prefix of a real id: not even the lock file is touched)
    if control is None:
        return _forget(store, session, root, learners, apply=True, step=_step)
    from .lock import LOCK_WAIT_S, knowledge_lock

    with knowledge_lock(control, wait_s=LOCK_WAIT_S) as got:  # (a probe holds it for an instant)
        if not got:
            return Forgotten(session, False, why="a digest runs")
        return _forget(store, session, root, learners, apply=True, step=_step)


def _forget(
    store: KnowledgeStore,
    session: str,
    root: Path | None,
    learners: list[Learner] | None,
    *,
    apply: bool,
    step: Callable[[str], None],
) -> Forgotten:
    assert valid_session_id(session)
    root = root or recordings_dir()
    folder = root / session
    note = _forget_note(store, session)
    ledger = store.ledger()  # strict: a locked ledger raises, it is never "empty"
    owed = _fed(store, session, ledger)
    if note.exists():
        prev = read_json(note, None)
        owed |= {str(n) for n in prev.get("owe", [])} if isinstance(prev, dict) else set()
    files = _session_files(store, session)
    gone_keys = sorted(k for k in rejected.keys(store, strict=True) if k.split("#", 1)[0] == session)
    out = Forgotten(session, False, owed=sorted(owed))
    out.own_files = sum(1 for _p, parent in files if parent.name == "labels")
    out.own_rejections = len(gone_keys)
    known = session in ledger["sessions"]
    out.removed = ([f"ledger.json: sessions/{session}"] if known else []) + [str(p) for p, _ in files]
    out.removed += [f"rejected.json: {k}" for k in gone_keys]
    if folder.is_dir():
        out.removed.append(str(folder))
    if not (out.removed or note.exists()):
        out.why = "unknown"  # nothing of it anywhere: nothing is written either (a typo, a prefix of a real id)
        return out
    if not apply:
        out.why = "dry run"
        return out
    if folder.is_dir() and being_written(folder):
        out.why = "being written"
        return out
    # 0. the note: what to owe, and "nothing digests it" from now on
    note.parent.mkdir(parents=True, exist_ok=True)
    write_json(note, {"session": session, "owe": sorted(owed), "unix": round(time.time(), 1)})
    step("note")

    def owe() -> None:
        led = store.ledger()
        led["sessions"].pop(session, None)
        pending = [str(n) for n in led.get("aggregate_pending", [])]  # every name already owed stays (review N2)
        led["aggregate_pending"] = pending + sorted(n for n in owed if n not in pending)
        store.write_ledger(led)

    try:
        # 1. the ledger: the entry gone, every section it fed owed, in one write
        owe()
        step("ledger")
        # 2. evidence, sidecars, labels - each checked right before it goes
        for p, parent in files:
            _remove(p, parent, session)
            step("removed")
        step("evidence")
        # 3. owed again: an aggregate that ran between 1 and 2 (an in-process one: the worker is locked out) rebuilt
        #    the sections WITH this session's evidence
        owe()
        step("owed again")
        # 4. its rejections (after the evidence: with the evidence still there they kept its trials out)
        if gone_keys:
            rejected.drop_session(store, session)
        step("rejections")
        # 5. the recording folder
        if folder.is_dir():  # (as listed: a FILE of that name is no session and is not deleted)
            _remove(folder, root, session)
        step("folder")
        # 6. done: the note goes last
        _remove(note, note.parent, session)
    except UnsafePathError:
        log.error("forget %s: refused to delete outside its folder", session, exc_info=True)
        out.why = "unsafe path"
        return out
    except OSError as exc:
        log.warning("forget %s: %s in use - call again", session, exc)
        out.why = BUSY
        return out
    out.done = True
    log.info("forgot session %s (sections owed: %s)", session, ", ".join(sorted(owed)) or "none")
    return out
