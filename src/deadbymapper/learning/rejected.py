"""Recordings the player rejected: a trial that went wrong (a broken recording, a wrong map, a match left early).

``knowledge/rejected.json`` is the player's word, written by the app only: ``{"trials": {"<session>#<trial>":
{"rejected_unix": t}}}``. Nothing is deleted by rejecting: ``KnowledgeStore.evidence`` leaves the trial out of
everything that is learned, its video is the first to go when the footage budget is full (``digest.prune_order``), and
taking the rejection back brings in again whatever is still there. Where it stops: what
OTHER sessions were extracted with (learned spots and the turn rate of the day) is not extracted anew, and items about a
whole session stay while one of its trials counts.

The app never writes the digest's ledger for this (the worker process may hold it open): which sections still contain a
rejected trial follows from a note the aggregates leave (``rejected_applied.json``: section -> the rejections it was
built with). A section built with other rejections than today's is owed a rebuild (``owed``).
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING, Any

from .store import _read_json, read_json, write_json

if TYPE_CHECKING:
    from .store import KnowledgeStore

log = logging.getLogger(__name__)

FILE = "rejected.json"
APPLIED = "rejected_applied.json"
LAZY_S = 60.0  # a section that takes longer to rebuild (the sound cues: minutes) follows with the next match instead


def trial_key(session: str, trial: int) -> str:
    return f"{session}#{int(trial)}"


def keys(store: KnowledgeStore) -> frozenset[str]:
    """``<session>#<trial>`` of every rejected trial."""
    doc = read_json(store.root / FILE, {})
    trials = doc.get("trials") if isinstance(doc, dict) else None
    return frozenset(str(k) for k in trials) if isinstance(trials, dict) else frozenset()


def set_rejected(store: KnowledgeStore, session: str, trial: int, on: bool) -> None:
    # strict, like the ledger: a file that stays locked raises - read as "nothing" it would be written back as that, and
    # every other rejection would be gone
    doc = _read_json(store.root / FILE, {}, strict=True)
    trials = dict(doc.get("trials") or {}) if isinstance(doc, dict) else {}
    key = trial_key(session, trial)
    if on:
        trials.setdefault(key, {"rejected_unix": round(time.time(), 1)})
    elif trials.pop(key, None) is None:
        return
    write_json(store.root / FILE, {"trials": trials})


def _of(gone: frozenset[str], session: str) -> set[int]:
    out = set()
    for k in gone:
        sess, _, n = k.rpartition("#")
        if sess == session and n.isdigit():
            out.add(int(n))
    return out


def _spans(store: KnowledgeStore, session: str) -> dict[int, tuple[int, int]]:
    """Every trial of the session and its time span, from the screen timeline and the routes (which are numbered
    like it); a trial only one of them knows counts too."""
    out: dict[int, tuple[int, int]] = {}
    for learner, kind, number in (("trial_timeline", "trial", "index"), ("trial_tracks", "track", "trial")):
        for i in (store.evidence_doc(learner, session) or {}).get("items", []):
            if isinstance(i, dict) and i.get("kind") == kind:
                out[int(i.get(number, 0))] = (int(i.get("start_ns", 0)), int(i.get("end_ns", 0)))
    return out


def whole(store: KnowledgeStore, session: str, gone: frozenset[str] | None = None) -> bool:
    """Every trial of the session is rejected: there is nothing left in it to learn from."""
    mine = _of(keys(store) if gone is None else gone, session)
    return bool(mine) and set(_spans(store, session)) <= mine


class Sieve:
    """Which evidence items belong to a rejected trial. An item names its trial, or a time inside one; an item about
    the whole session (the turn rate, the heartbeat windows) goes only when all its trials are rejected."""

    def __init__(self, store: KnowledgeStore, gone: frozenset[str] | None = None) -> None:
        self.store = store
        self.gone = keys(store) if gone is None else gone
        self._by_session: dict[str, tuple[set[int], bool, dict[int, tuple[int, int]]]] = {}

    def drops(self, session: str, item: dict[str, Any]) -> bool:
        if not self.gone:
            return False
        got = self._by_session.get(session)
        if got is None:
            mine = _of(self.gone, session)
            spans = _spans(self.store, session) if mine else {}
            got = self._by_session[session] = (mine, bool(mine) and set(spans) <= mine, spans)
        mine, everything, spans = got
        if not mine or everything:
            return everything
        number = item.get("trial", item.get("index") if item.get("kind") == "trial" else None)
        if isinstance(number, int):
            return number in mine
        for name in ("t_ns", "t0_ns", "start_ns"):
            t = item.get(name)
            if isinstance(t, int):
                return any(a <= t <= b for n, (a, b) in spans.items() if n in mine)
        return False


def note_applied(store: KnowledgeStore, section: str, gone: frozenset[str]) -> None:
    """``section`` was just built without the trials ``gone`` (the same reading its evidence was sieved with). A note
    that cannot be written leaves the section owed: it is built once more, never wrong."""
    try:
        doc = _read_json(store.root / APPLIED, {}, strict=True)
        doc = doc if isinstance(doc, dict) else {}
        if sorted(gone) != list(doc.get(section) or []):
            write_json(store.root / APPLIED, {**doc, section: sorted(gone)})
    except OSError:
        log.warning("could not note what %s was built without", section, exc_info=True)


def owed(store: KnowledgeStore) -> list[str]:
    """Sections built with other rejections than today's, where that makes a difference: the learner has evidence of a
    session concerned. Two small files unless something changed."""
    now = keys(store)
    doc = read_json(store.root / APPLIED, {})
    applied = doc if isinstance(doc, dict) else {}
    if not now and not any(applied.values()):
        return []
    root = store.root / "evidence"
    out = []
    for d in sorted(p for p in root.iterdir() if p.is_dir()) if root.is_dir() else []:
        changed = {k.rpartition("#")[0] for k in now ^ frozenset(applied.get(d.name) or [])}
        if not any(store.has_evidence(d.name, s) for s in changed):
            continue
        meta = store.section(d.name).get("_meta")
        cost = meta.get("aggregate_s") if isinstance(meta, dict) else None
        if isinstance(cost, (int, float)) and cost > LAZY_S:
            continue
        out.append(d.name)
    return out
