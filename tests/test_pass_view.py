"""``digest.PassView`` (review of M20): a view read once per pass says what ``needs_digest`` says without one, and a
view read while a digest writes can only make a session look MORE pending, never done when it is not."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import rejected
from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from test_learning_core import CountingLearner, make_session


class Plain(CountingLearner):
    """Reads no media (so a session rejected whole is skipped for it)."""

    name = "plain"
    needs_media = False

    def extract(self, session: SessionData, ctx: LearnerContext) -> list[dict[str, Any]]:
        return [{"bright": 1}]


class Stamped(Plain):
    """Reads something the player edits: a file in the knowledge folder (``input_stamp``)."""

    name = "stamped"

    def input_stamp(self, store: KnowledgeStore, session_id: str) -> str:
        p = store.root / f"edit_{session_id}.txt"
        return p.read_text(encoding="utf-8") if p.exists() else ""


def _both(d: Path, store: KnowledgeStore, learners: list[Any]) -> tuple[bool, bool, bool, bool]:
    view = dg.PassView.read(store, learners)
    return (
        dg.needs_digest(d, store, learners),
        dg.needs_digest(d, store, learners, view=view),
        dg.needs_digest(d, store, learners, stamps=False),
        dg.needs_digest(d, store, learners, stamps=False, view=view),
    )


def _same(d: Path, store: KnowledgeStore, learners: list[Any], want: bool) -> None:
    plain, viewed, plain_ns, viewed_ns = _both(d, store, learners)
    assert plain == viewed == want
    assert plain_ns == viewed_ns


def test_a_view_says_what_the_store_says_in_every_case(tmp_path):
    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    learners: list[Any] = [CountingLearner(), Plain(), Stamped()]
    d = make_session(root, "2026-01-01_000000")
    _same(d, store, learners, True)  # new
    assert dg.digest_session(d, store, learners).ok
    _same(d, store, learners, False)  # digested
    (store.root / f"edit_{d.name}.txt").write_text("moved", encoding="utf-8")
    _same(d, store, learners, True)  # the player's input changed: due again
    assert dg.digest_session(d, store, learners).ok
    _same(d, store, learners, False)
    bumped = [CountingLearner(), Plain(), Stamped()]
    bumped[1].version = 2
    _same(d, store, bumped, True)  # version bump
    (store.root / "evidence" / "bright" / f"{d.name}.json").unlink()
    _same(d, store, learners, True)  # on record, but the evidence is missing
    assert dg.digest_session(d, store, learners).ok
    _same(d, store, learners, False)
    rejected.set_rejected(store, d.name, 0, True)  # no timeline: the one trial = the whole session
    assert rejected.whole(store, d.name)
    _same(d, store, learners, False)
    _same(d, store, bumped, False)  # rejected whole: a non-media learner's bump teaches nothing
    media_bump = [CountingLearner(), Plain(), Stamped()]
    media_bump[0].version = 2
    _same(d, store, media_bump, True)  # ... but what only the video holds is still taken
    nomedia = make_session(root, "2026-01-02_000000", media=False)
    _same(nomedia, store, learners, True)
    assert dg.digest_session(nomedia, store, learners).ok
    _same(nomedia, store, media_bump, False)  # cannot improve without the video


@pytest.mark.parametrize("case", ["fresh", "version bump"])
def test_a_view_read_during_a_digest_never_says_done_too_early(tmp_path, monkeypatch, case):
    """Every write of a real digest is a moment a pass may read at. The view reads the ledger at one moment and the
    evidence listing at the same or a later one (``PassView.read``'s order). Whenever such a view says "not pending",
    the session must really be done from the listing's moment on."""
    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    learners: list[Any] = [CountingLearner(), Plain()]
    d = make_session(root, "2026-01-01_000000")
    if case == "version bump":
        assert dg.digest_session(d, store, learners).ok
        learners = [CountingLearner(), Plain()]
        learners[0].version = 2
    snaps: list[tuple[dict[str, Any], dict[str, frozenset[str]]]] = []

    def snap() -> None:
        snaps.append((copy.deepcopy(store.ledger()), dg.PassView.read_evidence(store, learners)))

    # (a context, never ``monkeypatch.undo()``: that would also end the isolation from the player's real folder)
    with monkeypatch.context() as mp:
        for name in ("write_ledger", "write_evidence", "clear_evidence"):
            real = getattr(KnowledgeStore, name)

            def wrapped(self: KnowledgeStore, *a: Any, _real: Any = real, **k: Any) -> Any:
                out = _real(self, *a, **k)
                snap()
                return out

            mp.setattr(KnowledgeStore, name, wrapped)
        snap()
        assert dg.digest_session(d, store, learners).ok
    assert len(snaps) >= 5
    gone = rejected.keys(store)

    def says(i: int, j: int) -> bool:
        return dg.needs_digest(d, store, learners, view=dg.PassView(snaps[i][0], gone, snaps[j][1]))

    truth = [says(k, k) for k in range(len(snaps))]
    assert truth[0] is True and truth[-1] is False
    for i in range(len(snaps)):
        for j in range(i, len(snaps)):
            if not says(i, j):
                assert not any(truth[j:]), (i, j, truth)
