"""The learner contract. One learner = one section of the knowledge base.

A learner is three pure functions (so everything is replayable and testable without the game):

    extract(session, ctx)  -> evidence items     small, JSON-serialisable, labelled slivers of ONE session
    aggregate(evidence)    -> knowledge section  rebuilt from ALL evidence every time (never incremental)
    evaluate(evidence)     -> metrics            how good is the knowledge? (held-out sessions where possible)

``aggregate`` always sees the whole evidence history, so an improved algorithm re-learns from every
session ever played, and a session can be removed without leaving a trace in the model. Evidence is
kept after the raw video/audio is pruned - it is the durable form of what a session taught us.

Rules for evidence (docs/FAIR_PLAY.md):
  * only things the player saw, heard or did; never other players' names (no name-plate crops);
  * small: numbers, short labels, short audio snippets or tight HUD crops as sidecar files;
  * every item carries enough context to be re-weighted later (timestamps, confidence, map id).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from .session import SessionData
from .store import KnowledgeStore


class DigestInterrupted(Exception):  # noqa: N818 - a control-flow signal, not an error
    """Raised by ``extract`` when ``ctx.should_stop()`` turned true (a trial started, the app is
    closing). Nothing is stored for that learner; the session stays pending and is retried later."""


@dataclass
class LearnerContext:
    """What a learner may use besides the session itself."""

    store: KnowledgeStore
    session_evidence: dict[str, list[dict[str, Any]]] = field(default_factory=dict)  # by learner name
    sidecar_dir: Path | None = None  # where this learner may write binary evidence for this session
    # Long extractions (video decoding, OCR, optical flow) must call ``checkpoint()`` every second or so
    # of work: learning never competes with a running trial.
    should_stop: Callable[[], bool] = lambda: False
    # Blocks while the game needs the machine (a trial is loading or running) and returns when the work
    # may go on - the digest worker process PAUSES instead of throwing a long extraction away (a
    # 25-minute session never finished in the two minutes between two public matches). Without it
    # (in-process digests: tests, tools/learn.py) nothing waits and ``should_stop`` alone decides.
    wait: Callable[[], None] = lambda: None

    def checkpoint(self) -> None:
        """Call inside long loops: pauses while a trial runs; raises DigestInterrupted when the digest
        must give up (the app is closing, or - in-process - a trial started)."""
        self.wait()
        if self.should_stop():
            raise DigestInterrupted

    def evidence_of(self, learner: str) -> list[dict[str, Any]]:
        """This session's evidence from a learner listed in ``requires`` (already extracted)."""
        return self.session_evidence.get(learner, [])

    def knowledge(self, section: str) -> dict[str, Any]:
        """Current aggregated knowledge (from earlier sessions) - e.g. calibrated HUD regions."""
        return self.store.section(section)


_pause = threading.local()


def breathe() -> None:
    """Call inside long ``aggregate`` / ``evaluate`` loops (roughly once a second of work). They get no
    ``checkpoint``: an aggregate is never abandoned half-way, but it must not run through a trial either
    - the digest sets what this waits for (``pausing``). Outside a digest it does nothing."""
    wait = getattr(_pause, "wait", None)
    if wait is not None:
        wait()


@contextmanager
def pausing(wait: Callable[[], None] | None) -> Iterator[None]:
    """While the block runs on this thread, ``breathe()`` calls ``wait``."""
    before = getattr(_pause, "wait", None)
    _pause.wait = wait
    try:
        yield
    finally:
        _pause.wait = before


@runtime_checkable
class Learner(Protocol):
    name: str  # knowledge section + evidence folder
    version: int  # bump when extract() changes: sessions whose media still exists are re-extracted
    requires: tuple[str, ...]  # learners whose evidence for the same session must exist first
    # Optional attribute ``uses: tuple[str, ...]``: soft dependencies - read through
    # ``ctx.evidence_of`` when present. Either kind of dependency being re-extracted re-extracts this
    # learner for that session as well (better labels upstream = better evidence downstream).
    needs_media: bool  # False: events.jsonl is enough (works after the media was pruned)
    # Optional attribute ``never_defer: bool``: its section is rebuilt after every session even while more are
    # queued (``digest.deferred_sections``) - other learners or the live app read the SECTION itself, which the
    # evidence links (requires / uses) do not show.

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]: ...

    def aggregate(self, evidence: list[dict[str, Any]], ctx: LearnerContext) -> dict[str, Any]: ...

    def evaluate(self, evidence: list[dict[str, Any]], knowledge: dict[str, Any]) -> dict[str, float]: ...

    def describe(self, knowledge: dict[str, Any]) -> list[str]:
        """Player-facing lines: what this knowledge is and how much of it there is."""
        ...


def ordered(learners: list[Learner]) -> list[Learner]:
    """Dependency order (``requires`` first). Unknown requirements and cycles raise ValueError."""
    by_name = {ln.name: ln for ln in learners}
    out: list[Learner] = []
    state: dict[str, int] = {}

    def visit(name: str, chain: tuple[str, ...]) -> None:
        if state.get(name) == 2:
            return
        if name not in by_name:
            raise ValueError(f"learner {chain[-1]!r} requires unknown learner {name!r}")
        if state.get(name) == 1:
            raise ValueError(f"learner dependency cycle: {' -> '.join((*chain, name))}")
        state[name] = 1
        for req in by_name[name].requires:
            visit(req, (*chain, name))
        # Optional ``uses``: learners this one reads WHEN they exist. They run first and their fresh
        # evidence makes this learner re-extract, but a missing one is not an error.
        for soft in getattr(by_name[name], "uses", ()):
            if soft in by_name:
                visit(soft, (*chain, name))
        state[name] = 2
        out.append(by_name[name])

    for ln in learners:
        visit(ln.name, ())
    return out
