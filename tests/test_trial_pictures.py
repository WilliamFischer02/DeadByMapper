"""What a map looked like outlives the full video: small pictures per trial (learners/trial_pictures.py), which video is
deleted first, and that everything kept counts against the one budget. Pictures here are drawn in code."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning.labels import write_manual_labels
from deadbymapper.learning.learner import LearnerContext, ordered
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import trial_pictures as tp
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization.track import TrackSamples
from test_learning_core import CountingLearner, make_session

S = 1_000_000_000


# --------------------------------------------------------------------------- which frames
def _input(seconds: float, *, keys: int = 1, yaw: Any = None):
    t = np.arange(0.0, seconds * 1000.0, 20.0)
    y = np.zeros_like(t) if yaw is None else np.asarray([yaw(x / 1000.0) for x in t], np.float64)
    return t, y, np.full(len(t), keys, np.int64)


def test_one_picture_a_second_while_moving_and_one_in_four_while_standing():
    ts = [i * S // 15 for i in range(15 * 40)]
    t, y, k = _input(41.0)
    assert len(tp.pick_frames(ts, [(0, 40 * S)], 0, t, y, k)) == 40
    still = tp.pick_frames(ts, [(0, 40 * S)], 0, t, y, np.zeros_like(k))
    assert len(still) == 10


def test_the_frame_with_the_slowest_camera_is_kept():
    ts = [i * S // 15 for i in range(15)]
    # a fast flick that rests between 0.6 and 0.8 s
    t, y, k = _input(2.0, yaw=lambda x: 4000.0 * min(x, 0.6) + 4000.0 * max(0.0, x - 0.8))
    (one,) = tp.pick_frames(ts, [(0, S - 1)], 0, t, y, k)
    assert 0.6 <= ts[one] / S <= 0.8


def test_nothing_outside_the_windows_and_nothing_without_input():
    ts = [i * S // 15 for i in range(15 * 20)]
    t, y, k = _input(21.0)
    got = tp.pick_frames(ts, [(5 * S, 8 * S)], 0, t, y, k)
    assert got and all(5 * S <= ts[i] <= 8 * S for i in got)
    assert tp.pick_frames(ts, [(0, 20 * S)], 0, np.zeros(0), np.zeros(0), np.zeros(0, np.int64)) == []


def test_a_last_hook_and_the_end_of_the_trial_are_never_kept():
    def st(t, s):
        return {"kind": "status", "t_ns": t * S, "status": s}

    win = [(0, 100 * S)]
    assert tp.lasting_windows([], [st(5, "hooked")], 0, 103 * S) == []
    assert tp.lasting_windows(win, [], 0, 103 * S) == [(0, 95 * S)]
    # the margin belongs to every window, not only to the last one (a window the Esc menu closed)
    assert tp.lasting_windows([(0, 10 * S), (20 * S, 100 * S)], [], 0, 103 * S) == [(0, 5 * S), (20 * S, 95 * S)]
    saved = [st(20, "carried"), st(25, "hooked"), st(40, "injured")]
    got = tp.lasting_windows(win, saved, 0, 103 * S, _walking(103, 40, 60))
    assert got == [(0, 23 * S), (40 * S, 95 * S)]
    # hooked and never anything else again: the result screen comes unannounced
    got = tp.lasting_windows(win, [*saved, st(60, "hooked")], 0, 103 * S, _walking(103, 40, 60))
    assert got == [(0, 23 * S), (40 * S, 58 * S)]
    # a hook read inside the margin does not give the margin back
    assert tp.lasting_windows(win, [st(98, "hooked"), st(103, "escaped")], 0, 103 * S) == [(0, 95 * S)]


def _walking(end_s: int, a: float, b: float) -> TrackSamples:
    """Forward held from ``a`` to ``b`` seconds, nothing else."""
    t = np.arange(0, end_s * 1000, 50, dtype=np.int64)
    return TrackSamples(t, np.zeros_like(t), ((t >= a * 1000) & (t < b * 1000)).astype(t.dtype))


def test_a_sacrifice_misread_as_injured_keeps_nothing():
    """2026-11-10_224642: hooked, then "injured" read during the sacrifice, then the scoreboard."""

    def st(t, s):
        return {"kind": "status", "t_ns": int(t * S), "status": s}

    tl = [st(580, "carried"), st(585.5, "hooked"), st(653.7, "injured"), st(669.1, "dead")]
    win, end = [(0, int(666.1 * S))], int(669.1 * S)
    for samples in (None, _walking(669, 0, 0), _walking(669, 0, 669)):  # even with the key held all the time
        assert tp.lasting_windows(win, tl, 0, end, samples) == [(0, 578 * S)]
    # off the hook for real, in a trial the player got out of: the trial goes on
    tl = [st(580, "carried"), st(585.5, "hooked"), st(600, "injured"), st(669.1, "escaped")]
    got = tp.lasting_windows(win, tl, 0, end, _walking(669, 600, 640))
    assert got == [(0, int(583.5 * S)), (600 * S, int(661.1 * S))]
    # ... and without a step of the player's own it stays closed
    assert tp.lasting_windows(win, tl, 0, end, _walking(669, 0, 0)) == [(0, int(583.5 * S))]
    # downed and picked up again, then killed on the ground: nothing after the last fall
    tl = [st(100, "downed"), st(120, "injured"), st(500, "downed"), st(669.1, "dead")]
    assert tp.lasting_windows(win, tl, 0, end, _walking(669, 120, 500)) == [(0, 498 * S)]


# --------------------------------------------------------------------------- the learner on a drawn video
def _track(end_ns: int) -> dict[str, Any]:
    t = np.arange(0, end_ns // 1_000_000 + 1, 20, dtype=np.int64)
    samples = TrackSamples(t, np.zeros_like(t), np.ones_like(t))
    return {"kind": "track", "trial": 0, "map_id": "test_realm.test_arena", "start_ns": 0, "end_ns": end_ns,
            "samples": samples.to_json()}  # fmt: skip


def _context(store: KnowledgeStore, sid: str, timeline: list[dict[str, Any]], **kw: Any) -> LearnerContext:
    return LearnerContext(
        store,
        {"trial_timeline": timeline, "trial_tracks": [_track(2 * S)]},
        store.evidence_dir(tp.NAME, sid),
        **kw,
    )


@pytest.fixture
def shown(monkeypatch):
    """The whole drawn video may be looked at, and the names stand in its left quarter."""
    from deadbymapper.ui import playback

    monkeypatch.setattr(playback, "safe_video_windows", lambda *a, **k: [(0, 2 * S)])
    monkeypatch.setattr(tp, "END_MARGIN_S", 0.0)  # (the drawn trial is two seconds long)
    monkeypatch.setattr(playback, "name_mask_rects", lambda *a, **k: ((0.0, 0.0, 0.25, 1.0),))
    return playback


def test_pictures_are_small_masked_and_readable_without_the_video(tmp_path, shown):
    store = KnowledgeStore(tmp_path / "know")
    d = make_session(tmp_path / "rec", "a")
    (item,) = tp.TrialPicturesLearner().extract(SessionData(d), _context(store, "a", []))
    assert item["n"] == 2 and item["map_id"] == "test_realm.test_arena" and item["bytes"] > 0
    for p in d.glob("*.mp4"):
        p.unlink()
    pics = list(tp.iter_pictures(store.evidence_dir(tp.NAME, "a") / item["file"]))
    assert len(pics) == 2 and pics[0][0] < pics[1][0]
    for _t, img in pics:
        assert img.shape[1] <= tp.WIDTH
        assert img[:, : int(img.shape[1] * 0.2)].max() <= 12  # the name column is black
    assert pics[1][1][:, 100:].mean() > 60  # ... and the rest is the picture


def test_no_safe_window_or_no_name_mask_keeps_nothing(tmp_path, shown, monkeypatch):
    store = KnowledgeStore(tmp_path / "know")
    session = SessionData(make_session(tmp_path / "rec", "a"))
    monkeypatch.setattr(shown, "name_mask_rects", lambda *a, **k: ())
    (item,) = tp.TrialPicturesLearner().extract(session, _context(store, "a", []))
    assert item["n"] == 0 and item["why"] == "no name mask"
    monkeypatch.setattr(shown, "safe_video_windows", lambda *a, **k: [])
    (item,) = tp.TrialPicturesLearner().extract(session, _context(store, "a", []))
    assert item["n"] == 0 and "looked at" in item["why"]
    assert not list(store.evidence_dir(tp.NAME, "a").glob("*.zip"))


def test_the_learner_runs_in_the_digest_after_the_route_and_holds_the_pruner_back():
    names = [ln.name for ln in ordered(all_learners())]
    assert names.index(tp.NAME) > names.index("trial_tracks") > names.index("trial_timeline")
    assert next(ln for ln in all_learners() if ln.name == tp.NAME).needs_media


def test_a_newer_version_keeps_the_pictures_of_a_deleted_video(tmp_path, shown):
    class Stub(CountingLearner):
        needs_media = False

        def __init__(self, name: str, requires: tuple[str, ...], items: list[dict[str, Any]]) -> None:
            super().__init__()
            self.name, self.requires, self.items = name, requires, items

        def extract(self, session, ctx):
            return self.items

        def aggregate(self, evidence, ctx):
            return {"bright": 0}

    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    d = make_session(root, "a")
    up = [Stub("trial_timeline", (), []), Stub("trial_tracks", ("trial_timeline",), [_track(2 * S)])]
    ln = tp.TrialPicturesLearner()
    assert dg.digest_session(d, store, [*up, ln]).ok
    path = store.evidence_dir(tp.NAME, "a") / store.evidence_doc(tp.NAME, "a")["items"][0]["file"]
    before = path.read_bytes()
    assert dg.prune_media(store, 0.0, [*up, ln], root) == ["a"]
    ln.version += 1
    for u in up:
        u.version += 1  # everything upstream is redone too
    dg.digest_session(d, store, [*up, ln])
    assert path.read_bytes() == before and store.section(tp.NAME)["trials"] == 1


# --------------------------------------------------------------------------- which video goes first
def test_placed_trials_go_before_waiting_ones_and_the_newest_last(tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "NEWEST_KEPT", 1)
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    dirs = [make_session(root, n) for n in ("a", "b", "c", "d")]
    for d in dirs:
        dg.digest_session(d, store, [ln])
        store.write_evidence("trial_timeline", d.name, 1, [{"kind": "trial", "index": 0}])
    for placed in ("c", "d"):
        write_manual_labels(
            store, placed, [{"kind": "alignment", "trial": 0, "x0": 1, "y0": 1, "psi_deg": 0}], "review"
        )
    assert [d.name for d in dg.prune_order(dirs, store)] == ["c", "a", "b", "d"]
    size = dg.media_bytes(root)
    assert dg.prune_media(store, size * 0.8 / 1e9, [ln], root) == ["c"]


def test_the_video_budget_is_for_video_and_extracted_data_is_measured_beside_it(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    for n in "ab":
        dg.digest_session(make_session(root, n), store, [ln])
    size = dg.media_bytes(root)
    on_disk = sum(p.stat().st_size for top in (store.root, root) for p in top.rglob("*") if p.is_file())
    assert dg.kept_bytes(store, root) == on_disk - size
    (store.evidence_dir("bright", "a") / "big.bin").write_bytes(b"x" * (3 * size))
    assert dg.prune_media(store, size * 1.2 / 1e9, [ln], root) == []  # extracted data never costs a video


def test_extracted_data_over_its_limit_thins_the_best_covered_map_and_nothing_else(tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "MIN_PICTURE_SETS", 2)
    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    root.mkdir()
    size = 100_000
    for sid, map_id in (("s1", "m.a"), ("s2", "m.b"), ("s3", "m.a"), ("s4", "m.a"), ("s5", "m.a"), ("s6", "m.b")):
        (store.evidence_dir(tp.NAME, sid) / "trial_00.zip").write_bytes(b"x" * size)
        item = {"kind": "pictures", "trial": 0, "map_id": map_id, "n": 9, "bytes": size, "file": "trial_00.zip"}
        store.write_evidence(tp.NAME, sid, 1, [item])
    (store.evidence_dir("bright", "s1") / "numbers.bin").write_bytes(b"x" * size)
    assert dg.thin_pictures(store, 1.0, root) == []
    limit = (dg.kept_bytes(store, root) - 1.5 * size) / 1e9
    assert dg.thin_pictures(store, limit, root) == ["s1/trial_00.zip", "s3/trial_00.zip"]
    gone = store.evidence_doc(tp.NAME, "s1")["items"][0]
    assert gone["n"] == 0 and gone["file"] == "" and gone["why"] == "thinned"
    assert dg.thin_pictures(store, 0.0, root) == []  # two sets a map: as thin as it gets, whatever the limit
    assert (store.evidence_dir("bright", "s1") / "numbers.bin").exists()


def test_a_picture_file_in_use_costs_no_other_set_and_goes_next_time(tmp_path, monkeypatch):
    monkeypatch.setattr(dg, "MIN_PICTURE_SETS", 1)
    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    root.mkdir()
    size = 100_000
    for sid in ("s1", "s2", "s3"):
        (store.evidence_dir(tp.NAME, sid) / "trial_00.zip").write_bytes(b"x" * size)
        item = {"kind": "pictures", "trial": 0, "map_id": "m.a", "n": 9, "bytes": size, "file": "trial_00.zip"}
        store.write_evidence(tp.NAME, sid, 1, [item])
    held = store.evidence_dir(tp.NAME, "s1") / "trial_00.zip"
    unlink = type(held).unlink

    def locked(self, missing_ok=False):
        if self == held:
            raise PermissionError("in use")
        unlink(self, missing_ok=missing_ok)

    limit = (dg.kept_bytes(store, root) - 0.5 * size) / 1e9
    with monkeypatch.context() as m:
        m.setattr(type(held), "unlink", locked)
        assert dg.thin_pictures(store, limit, root) == []
    assert held.exists() and (store.evidence_dir(tp.NAME, "s2") / "trial_00.zip").exists()
    assert dg.thin_pictures(store, 1.0, root) == []
    assert not held.exists()  # nothing names it any more: swept
    assert (store.evidence_dir(tp.NAME, "s2") / "trial_00.zip").exists()


def test_the_service_measures_and_thins_extracted_data_after_a_digest(tmp_path, monkeypatch):
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.learning.service import LearnService

    store, root = KnowledgeStore(tmp_path / "know"), tmp_path / "rec"
    make_session(root, "a")
    asked = []
    monkeypatch.setattr(dg, "thin_pictures", lambda st, gb, r: asked.append(gb) or [])
    kw = {"store": store, "learners": [CountingLearner()], "root": root}
    svc = LearnService(EventBus(synchronous=True), ManualClock(), **kw)
    assert svc.step() is True and asked == []  # far below 15 GB
    (store.evidence_dir("bright", "a") / "big.bin").write_bytes(b"x" * 20_000_000)
    make_session(root, "b")
    svc.keep_extracted_gb = 0.01
    assert svc.step() is True and asked == [0.01]
    assert svc.view().extracted_gb == 0.02


def test_trials_just_played_come_before_old_ones_a_new_learner_wants_again(tmp_path):
    store, root, ln = KnowledgeStore(tmp_path / "know"), tmp_path / "rec", CountingLearner()
    for n in "ab":
        dg.digest_session(make_session(root, n), store, [ln])
    make_session(root, "c")
    again = CountingLearner()
    again.version = ln.version + 1
    assert [d.name for d in dg.pending_sessions(store, [again], root)] == ["c", "a", "b"]
