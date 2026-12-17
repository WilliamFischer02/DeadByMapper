"""The movement the picture shows, stored as numbers while the video exists (learners/camera_motion.py). The video is
drawn in code: a texture that slides sideways, which is what a camera turn looks like."""

from __future__ import annotations

import math

import cv2
import numpy as np

from deadbymapper.learning.learner import LearnerContext, ordered
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import camera_motion as cm
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from test_learning_core import make_session
from test_trial_pictures import _track

S = 1_000_000_000
TURN_DEG = 4.0  # per frame pair


def _turning_session(root):
    """The frames of the tiny session replaced by a distant scene seen by a camera that turns right."""
    d = make_session(root, "a")
    rng = np.random.default_rng(3)
    w, h = 320, 180
    f = w / 2 / math.tan(math.radians(95.0) / 2)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (h * 2, 4000), np.uint8), (0, 0), 3)
    scene = cv2.normalize(scene, None, 0, 255, cv2.NORM_MINMAX)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    phi = np.arctan((xx - (w - 1) / 2) / f)
    my = (yy - (h - 1) / 2) * np.cos(phi) + h
    out = cv2.VideoWriter(str(d / "frames_000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (w, h))
    for i in range(20):
        mx = (phi + math.radians(TURN_DEG * i)) * f + 400
        g = cv2.remap(scene, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR)
        out.write(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    out.release()
    return d


def test_the_turn_is_measured_and_survives_without_the_video(tmp_path, monkeypatch):
    from deadbymapper.ui import playback

    monkeypatch.setattr(playback, "safe_video_windows", lambda *a, **k: [(0, 2 * S)])
    store = KnowledgeStore(tmp_path / "know")
    d = _turning_session(tmp_path / "rec")
    ctx = LearnerContext(
        store, {"trial_timeline": [], "trial_tracks": [_track(2 * S)]}, store.evidence_dir(cm.NAME, "a")
    )
    (item,) = cm.CameraMotionLearner().extract(SessionData(d), ctx)
    assert item["n"] == 19 and item["turn_seen"] > 0.8
    for p in d.glob("*.mp4"):
        p.unlink()
    m = cm.load_motion(store.evidence_dir(cm.NAME, "a") / item["file"])
    assert set(m) == set(cm.COLUMNS) and all(len(v) == 19 for v in m.values())
    assert abs(float(np.nanmedian(m["yaw_deg"])) - TURN_DEG) < 0.6  # clockwise +, in degrees
    assert np.allclose(np.diff(m["t_ms"]), 100.0, atol=1.0)


def test_nothing_is_measured_outside_the_players_own_picture(tmp_path, monkeypatch):
    from deadbymapper.ui import playback

    monkeypatch.setattr(playback, "safe_video_windows", lambda *a, **k: [])
    store = KnowledgeStore(tmp_path / "know")
    ctx = LearnerContext(
        store, {"trial_timeline": [], "trial_tracks": [_track(2 * S)]}, store.evidence_dir(cm.NAME, "a")
    )
    (item,) = cm.CameraMotionLearner().extract(SessionData(make_session(tmp_path / "rec", "a")), ctx)
    assert item["n"] == 0 and item["file"] == ""
    assert cm.CameraMotionLearner().describe(cm.CameraMotionLearner().aggregate([item], ctx)) == []


def test_it_runs_after_the_route_and_before_a_video_may_go():
    names = [ln.name for ln in ordered(all_learners())]
    assert names.index(cm.NAME) > names.index("trial_tracks")
    assert next(ln for ln in all_learners() if ln.name == cm.NAME).needs_media
