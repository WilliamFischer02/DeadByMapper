"""The footage check of a stretch that came out wrong: where the counted direction left the picture.

Pure part on synthetic keyframes; the frame part on a video drawn in code (a random texture seen through a
rotating pinhole camera - no game picture); the learner in the digest: written AFTER the events-only review,
"no video any more" without video, and a digest ended or stopped inside it claims nothing."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
import pytest

from deadbymapper.learning import digest as dg
from deadbymapper.learning import footage as fp
from deadbymapper.learning.learner import DigestInterrupted, ordered
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import leg_footage as lf
from deadbymapper.learning.learners import leg_review as lrl
from deadbymapper.learning.placement import place_trial
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.localization import leg_picture as lp
from deadbymapper.localization.track import TrackSamples
from test_learning_core import make_session
from test_leg_review_learner import SID, Killed, StubTracks, _pins, track  # noqa: F401  (fixture)


# =========================================================================== pure part
def synthetic(drop_at: float | None = None, drop_deg: float = 30.0, still: tuple[float, float] | None = None):
    """Keyframes every 0.25 s over 60 s, the camera turning smoothly; pair shifts as the picture would give them
    (true turn / gain); counted heading = true, minus ``drop_deg`` from ``drop_at`` on (counts lost)."""
    t = np.arange(0.0, 60.0, 0.25)
    true_h = 40.0 * np.sin(t / 7.0)
    kfs = [lp.Keyframe(float(x), float(x) * 3.0, 0, True) for x in t]
    shifts = []
    for i, j in lp.pair_plan(kfs):
        par = 0.0 if still and still[0] <= t[i] and t[j] <= still[1] and j == i + 1 else 2.0
        shifts.append(lp.PairShift(i, j, float(true_h[j] - true_h[i]) / lp.GAIN_COMP, 120, par, 200))
    counted = true_h.copy()
    if drop_at is not None:
        counted[t >= drop_at] -= drop_deg
    return kfs, shifts, counted


def test_clean_footage_says_nothing():
    kfs, shifts, h = synthetic()
    chk = lp.check_window(kfs, shifts, h, 0.0, 60.0)
    assert chk.jumps == [] and chk.observed_frac > 0.9 and abs(chk.drift_deg) < 2.0 and chk.still_spans == []
    assert lp.picture_sentence(chk.to_json()) == "Footage: no moment stood out where the picture and the mouse parted."
    assert "only part" in lp.picture_sentence({**chk.to_json(), "complete": False})


@pytest.mark.parametrize("deg", [30.0, -25.0])
def test_lost_counts_are_found_at_their_moment_with_their_size(deg):
    kfs, shifts, h = synthetic(drop_at=31.0, drop_deg=deg)
    chk = lp.check_window(kfs, shifts, h, 0.0, 60.0)
    assert len(chk.jumps) == 1
    j = chk.jumps[0]
    assert j.t0_s - 0.5 <= 31.0 <= j.t1_s + 0.5
    assert abs(j.size_deg + deg) <= 2 * j.sigma_deg + 1.0 and j.cover >= lp.JUMP_MIN_COVER and j.frames > 10
    text = lp.picture_sentence(chk.to_json())
    assert text.startswith("Footage: at 0:2") and f"{abs(deg):.0f} degrees" in text


def test_keys_held_while_the_picture_stands_still():
    kfs, shifts, h = synthetic(still=(10.0, 15.0))
    chk = lp.check_window(kfs, shifts, h, 0.0, 60.0)
    assert len(chk.still_spans) == 1 and chk.still_spans[0][0] == pytest.approx(10.0, abs=0.3)
    assert chk.still_keys_s >= 4.5 and "the picture stood still" in lp.picture_sentence(chk.to_json())


def test_a_carry_splits_the_pairs_and_a_pruned_video_says_so():
    kfs = [lp.Keyframe(x, x, 0 if x < 5 else 1, True) for x in np.arange(0.0, 10.0, 0.25)]
    assert all((kfs[i].t_s < 5) == (kfs[j].t_s < 5) for i, j in lp.pair_plan(kfs))
    assert "video of this trial is gone" in lp.picture_sentence({"video": False, "why": "no video any more"})
    assert [w[0] for w in lp.leg_windows(30.0, 60.0)] == ["start", "end", "stretch"]


# =========================================================================== frames drawn in code
W, H, FPS = 640, 360, 10
PANO = np.random.default_rng(3).integers(0, 255, (H, 3600), dtype=np.uint8)  # 0.1 deg per column, 360 deg
PANO = np.repeat(np.repeat(PANO[:, ::4], 4, axis=1), 1, axis=0)  # blobs ORB can find
PANO = np.ascontiguousarray(np.clip(PANO.astype(np.int16) * 1, 0, 255).astype(np.uint8))


def render(heading_deg: float) -> np.ndarray:
    f = 0.5 / math.tan(math.radians(95.0) / 2)  # perception.place.focal, in frame widths
    x = (np.arange(W) + 0.5) / W - 0.5
    theta = np.degrees(np.arctan2(x, f)) + heading_deg
    cols = np.round(theta * 10.0).astype(int) % PANO.shape[1]
    g = PANO[:, cols]
    return np.dstack([g, g, g])


class FakeVideo:
    """A session whose 'video' is the texture seen at the TRUE heading of each moment."""

    def __init__(self, start_ns: int, true_h, dur_s: float) -> None:
        self.start_ns, self.true_h, self.dur = start_ns, true_h, dur_s
        self.has_video, self.closed = True, 0

    def iter_frames(self, lo: int, hi: int):
        for k in range(int(self.dur * FPS) + 1):
            ts = self.start_ns + int(k * 1e9 / FPS)
            if lo <= ts <= hi:
                yield ts, render(self.true_h(k / FPS))

    def close(self) -> None:
        self.closed += 1


def test_the_frame_part_finds_counts_dropped_from_a_real_rendering():
    def true_h(t: float) -> float:
        return 25.0 * math.sin(t / 3.0)

    t = np.arange(0.0, 24.0, 0.01)
    lost = np.where(t >= 12.0, 30.0, 0.0)  # the camera turned 30 deg that the mouse counts do not have
    yaw = np.round((np.array([true_h(x) for x in t]) - lost) / 0.1).astype(np.int64)
    samples = TrackSamples((t * 1000).astype(np.int64), yaw, np.ones(len(t), np.int64))
    start = 10**12
    vid = FakeVideo(start, true_h, 24.0)
    foot = fp.Footage()
    fp.measure(vid, foot, start, 0.0, 24.0, samples=samples, dpc=0.1, path_at=lambda x: 0.5 * x, carry_at=lambda x: 0,
              keys_at=lambda x: True, windows_ns=[(start, start + int(30e9))], mask_rects=[(0.0, 0.25, 0.22, 0.75)],
              deadline=time.monotonic() + 120)  # fmt: skip
    assert len(foot.kfs) > 40 and len(foot.shifts) > 100 and vid.closed
    h = lp.counted_heading_at(samples.t_ms, samples.yaw, 0.1, [k.t_s for k in foot.kfs])
    chk = lp.check_window(foot.kfs, foot.shifts, h, 0.0, 24.0)
    assert len(chk.jumps) == 1 and chk.jumps[0].t0_s - 1.0 <= 12.0 <= chk.jumps[0].t1_s + 1.0
    assert chk.jumps[0].size_deg == pytest.approx(-30.0, abs=2 * chk.jumps[0].sigma_deg + 2.0)
    # measuring the same span again costs nothing; a spent budget stops it and keeps what it has
    n = len(foot.kfs)
    fp.measure(vid, foot, start, 0.0, 24.0, samples=samples, dpc=0.1, path_at=lambda x: 0.5 * x, carry_at=lambda x: 0,
              keys_at=lambda x: True, windows_ns=[(start, start + int(30e9))], mask_rects=[], deadline=0.0)  # fmt: skip
    assert len(foot.kfs) == n
    foot2 = fp.Footage()
    with pytest.raises(fp.OutOfTimeError):
        fp.measure(vid, foot2, start, 0.0, 24.0, samples=samples, dpc=0.1, path_at=lambda x: 0.0,
                  carry_at=lambda x: 0, keys_at=lambda x: True, windows_ns=[(start, start + int(30e9))],
                  mask_rects=[], deadline=0.0)  # fmt: skip


def test_the_name_column_is_black_before_anything_looks():
    img = np.full((100, 200, 3), 200, np.uint8)
    out = fp.mask_frame(img, [(0.0, 0.25, 0.22, 0.5)])
    assert out[25:75, 0:44].max() == 0 and out[0:24].min() == 200 and img.min() == 200  # a copy


# =========================================================================== in the digest
def _turned(track, deg: float = 35.0):  # noqa: F811
    """The moved generators as if the counted heading lost ``deg`` after the first stop: every later pin turned
    about the first one."""
    from deadbymapper.localization.route_bend import Pin

    pins = _pins(track)
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    p0 = pins[0]
    return [p0] + [Pin(p.t, p.what, p0.x + c * (p.x - p0.x) - s * (p.y - p0.y),
                       p0.y + s * (p.x - p0.x) + c * (p.y - p0.y)) for p in pins[1:]]  # fmt: skip


def _setup(tmp_path, track):  # noqa: F811
    store = KnowledgeStore(tmp_path / "kb")
    sess = make_session(tmp_path / "rec", SID, media=False)
    tracks = StubTracks([track])
    return store, sess, tracks, [tracks, lrl.LegReviewLearner(), lf.LegFootageLearner()]


def test_registered_after_the_review_and_without_video_it_says_so(tmp_path, track):  # noqa: F811
    names = [x.name for x in ordered(all_learners())]
    assert names.index("leg_footage") > names.index("leg_review")
    store, sess, tracks, learners = _setup(tmp_path, track)
    dg.digest_session(sess, store, learners)
    assert not dg.needs_digest(sess, store, learners)  # nothing moved: nothing to do for either
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_turned(track))
    report = dg.digest_session(sess, store, learners)
    assert report.ok and not dg.needs_digest(sess, store, learners)
    legs = lrl.leg_reviews(store, SID, 0)
    looked = [lg for lg in legs if "picture" in lg]
    assert looked and all(lf.wants_picture(lg) for lg in looked)
    assert all(lg["picture"]["why"] == "no video any more" for lg in looked)
    assert all("video of this trial is gone" in lg["picture_text"] for lg in looked)
    assert not lf.footage_pending(store, SID, 0)
    assert store.ledger()["sessions"][SID]["learners"]["leg_footage"]["stamp"] == lrl.session_stamp(store, SID)


@pytest.mark.parametrize("how", ["ended", "stopped"])
def test_ended_or_stopped_inside_the_footage_the_review_stands_and_the_footage_is_owed(tmp_path, track, monkeypatch,  # noqa: F811
                                                                                    how):  # fmt: skip
    store, sess, tracks, learners = _setup(tmp_path, track)
    place_trial(store, SID, 0, 40.0, 50.0, 0.0, pins=_turned(track))
    real = lf.footage_session

    def dies(*a: Any, **k: Any) -> list[dict[str, Any]]:
        raise Killed if how == "ended" else DigestInterrupted

    monkeypatch.setattr(lf, "footage_session", dies)
    if how == "ended":
        with pytest.raises(Killed):
            dg.digest_session(sess, store, learners)
    else:
        report = dg.digest_session(sess, store, learners, should_stop=lambda: False)
        assert report.skipped["leg_footage"] == "interrupted"
    rec = store.ledger()["sessions"][SID]["learners"]
    assert "leg_footage" not in rec and rec["leg_review"]["stamp"] == lrl.session_stamp(store, SID)
    assert lrl.leg_reviews(store, SID, 0)  # the events-only review was written first: the page has it
    assert lf.footage_pending(store, SID, 0) and dg.needs_digest(sess, store, learners)
    monkeypatch.setattr(lf, "footage_session", real)
    report = dg.digest_session(sess, store, learners)
    assert report.ok and report.extracted.get("leg_footage") and "leg_review" not in report.extracted
    assert not dg.needs_digest(sess, store, learners) and not lf.footage_pending(store, SID, 0)
    assert "aggregate_pending" not in store.ledger()


def test_the_pictures_turn_is_evidence_only_until_its_bench_passes(monkeypatch):
    assert lf.PICTURE_CAUSES is False
    leg = {"cause": "unknown", "turn_cause": "unknown",
           "text": "Between generator 2 and generator 3 the direction was off by 40 degrees: nothing in the recording "
                   "explains it.",
           "picture": {"video": True, "jumps": [{"t0": 190.0, "t1": 196.0, "size_deg": -35.0, "sigma_deg": 3.0,
                                                 "pairs": 30, "frames": 40, "counted_turn_deg": 1.0}]}}  # fmt: skip
    leg["picture_text"] = lp.picture_sentence(leg["picture"])
    lf.picture_cause(leg)
    assert leg["cause"] == "unknown"  # OFF: the review's cause stands, the picture is a sentence beside it
    monkeypatch.setattr(lf, "PICTURE_CAUSES", True)
    lf.picture_cause(leg)
    assert leg["cause"] == "picture_turn"
    assert leg["text"] == ("Between generator 2 and generator 3 the direction was off by 40 degrees: at 3:10 the "
                           "picture turned about 35 degrees without the mouse.")  # fmt: skip
    carried = {"cause": "carried", "turn_cause": "carried", "text": "x", "picture": leg["picture"]}
    lf.picture_cause(carried)
    assert carried["cause"] == "carried"  # the events' own cause is never replaced
