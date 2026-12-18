"""The picture's field of view measured in the opening swing (learners/picture_fov.py). Every picture is drawn in code:
a textured far scene seen by a pinhole camera that turns about its centre, and a wall a metre away seen by a camera that
orbits the character (what the game's swing does next to a wall)."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from deadbymapper.learning.learner import LearnerContext
from deadbymapper.learning.learners import all_learners
from deadbymapper.learning.learners import picture_fov as pf
from deadbymapper.learning.session import SessionData
from deadbymapper.learning.store import KnowledgeStore
from test_learning_core import make_session

S = 1_000_000_000
W, H = 1280, 720


def _texture(seed: int, w: int, h: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    tex = cv2.GaussianBlur(rng.integers(0, 255, (h, w), np.uint8), (0, 0), 2.0)
    for _ in range(w * h // 3000):  # corners and blobs for the feature detector
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        s = int(rng.integers(3, 14))
        cv2.rectangle(tex, (x, y), (x + s, y + int(rng.integers(3, 14))), int(rng.integers(0, 255)), -1)
    return cv2.normalize(tex, None, 30, 225, cv2.NORM_MINMAX)


_SKY = _texture(1, 8192, 1600)
_WALL = _texture(2, 4000, 1600)


def _rays(fov_deg: float, yaw_deg: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    f = pf.focal_of_fov(fov_deg, W)
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float64)
    x, y, z = (xx - (W - 1) / 2) / f, (yy - (H - 1) / 2) / f, np.ones_like(xx)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    return c * x + s * z, y, -s * x + c * z  # world directions, yaw clockwise seen from above (+x right, +z ahead)


def far_frame(fov_deg: float, yaw_deg: float) -> np.ndarray:
    """A scene at infinity: the camera's centre does not matter."""
    dx, dy, dz = _rays(fov_deg, yaw_deg)
    az = np.arctan2(dx, dz)
    el = np.arctan2(dy, np.hypot(dx, dz))
    mx = ((az / (2 * math.pi)) % 1.0) * _SKY.shape[1]
    my = (el / math.radians(60) * 0.5 + 0.5) * _SKY.shape[0]
    g = cv2.remap(_SKY, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_LINEAR, borderValue=128)
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


def wall_frame(fov_deg: float, yaw_deg: float, arm_m: float = 2.7, wall_m: float = 1.0) -> np.ndarray:
    """A wall ``wall_m`` beyond the character, the camera ``arm_m`` behind her on a circle around her (the swing)."""
    dx, dy, dz = _rays(fov_deg, yaw_deg)
    c, s = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    cx, cz = -arm_m * s, -arm_m * c  # behind the pivot, looking along the yaw
    t = (wall_m - cz) / np.where(np.abs(dz) < 1e-6, 1e-6, dz)
    u, v = cx + t * dx, t * dy
    mx = (u * 200.0 + _WALL.shape[1] / 2).astype(np.float32)  # 200 px per metre of wall
    my = (v * 200.0 + _WALL.shape[0] / 2).astype(np.float32)
    g = cv2.remap(_WALL, mx, my, cv2.INTER_LINEAR, borderValue=128)
    g[t <= 0] = 128
    return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)


@pytest.mark.parametrize("fov", [87.0, 96.0])
def test_a_turning_camera_over_far_scenery_gives_its_focal_length_within_one_percent(fov):
    frames = [far_frame(fov, 2.0 * i) for i in range(30)]
    res = pf.focal_from_frames(frames)
    assert res["accepted"] >= pf.MIN_PAIRS, res
    assert abs(res["fov_deg"] - fov) <= 0.01 * fov, res


def test_the_letterboxed_16_10_frame_measures_the_16_9_picture():
    frames = []
    for i in range(30):
        img = np.zeros((800, W, 3), np.uint8)
        img[40:760] = far_frame(96.0, 2.0 * i)
        frames.append(img)
    res = pf.focal_from_frames(frames)
    assert abs(res["fov_deg"] - 96.0) <= 0.96, res


def test_a_wall_a_metre_away_is_rejected_by_the_picture_itself():
    frames = [wall_frame(96.0, -30.0 + 2.0 * i) for i in range(30)]
    res = pf.focal_from_frames(frames)
    assert "fov_deg" not in res, res
    assert res["reasons"].get("not a pure turn", 0) > res["accepted"], res


def test_a_camera_that_stands_still_gives_nothing():
    frames = [far_frame(96.0, 10.0) for _ in range(20)]
    res = pf.focal_from_frames(frames)
    assert "fov_deg" not in res and res["accepted"] == 0, res


def test_rotation_residual_is_zero_for_a_pure_turn_and_large_for_a_translation():
    rng = np.random.default_rng(0)
    f = pf.focal_of_fov(96.0)
    p0 = rng.uniform(-500, 500, (200, 2))
    t = math.radians(8.0)
    b = np.column_stack([p0 / f, np.ones(200)])
    r = np.array([[math.cos(t), 0, math.sin(t)], [0, 1, 0], [-math.sin(t), 0, math.cos(t)]])
    q = b @ r.T
    p1 = q[:, :2] / q[:, 2:3] * f
    resid, turn = pf.rotation_residual_px(p0, p1, f)
    assert resid < 1e-6 and abs(turn - 8.0) < 1e-6
    depth = rng.uniform(1.0, 3.0, 200)  # the same turn, plus a 0.3 m step sideways in front of near points
    pts = b * depth[:, None]
    pts[:, 0] -= 0.3
    q = pts @ r.T
    p1 = q[:, :2] / q[:, 2:3] * f
    assert pf.rotation_residual_px(p0, p1, f)[0] > 5.0


# ------------------------------------------------------------------------------------- setups and publishing
def _gs(fov="87", x="2560", y="1600"):
    return {"FieldOfView": fov, "ResolutionSizeX": x, "ResolutionSizeY": y, "HudScaleFactor": "100"}


def test_the_setup_key_is_the_sessions_own_resolution_and_ini_value():
    assert pf.setup_key(_gs()) == "FieldOfView=87|Resolution=2560x1600"
    assert pf.setup_key({"FieldOfView": "95"}) == "FieldOfView=95|Resolution=?"
    assert pf.pools_into("FieldOfView=87|Resolution=?", "FieldOfView=87|Resolution=2560x1600")
    assert not pf.pools_into("FieldOfView=87|Resolution=2560x1600", "FieldOfView=87|Resolution=?")
    assert not pf.pools_into("FieldOfView=95|Resolution=?", "FieldOfView=87|Resolution=2560x1600")


def _ev(vals, key="FieldOfView=87|Resolution=2560x1600", sessions=None):
    return [
        {"kind": "fov", "fov_deg": v, "setup": key, "_session": (sessions or [f"s{i}" for i in range(len(vals))])[i]}
        for i, v in enumerate(vals)
    ]


def test_a_setup_is_published_only_with_enough_trials_and_a_tight_value():
    few = pf.aggregate_fov(_ev([96.0, 95.5, 96.5, 96.2]))
    e = few["by_setup"]["FieldOfView=87|Resolution=2560x1600"]
    assert not e["published"] and "4 of 5" in e["why_not"]
    assert pf.learned_fov(few, _gs()) is None  # the app keeps the ini value
    ok = pf.aggregate_fov(_ev([96.0, 95.5, 96.5, 96.2, 95.8, 97.0]))
    got = pf.learned_fov(ok, _gs())
    assert got is not None and abs(got[0] - 96.1) < 0.3 and pf.SIGMA_FLOOR_DEG <= got[1] <= pf.MAX_SIGMA_DEG
    wide = pf.aggregate_fov(_ev([80.0, 110.0, 90.0, 104.0, 85.0, 99.0]))
    assert pf.learned_fov(wide, _gs()) is None
    odd = pf.aggregate_fov(_ev([140.0] * 6))
    assert pf.learned_fov(odd, _gs()) is None
    assert pf.learned_fov(ok, _gs(fov="95")) is None  # another setup learned nothing


def test_one_outlier_trial_does_not_move_the_value():
    agg = pf.aggregate_fov(_ev([96.0, 95.5, 96.5, 96.2, 95.8, 116.0]))
    assert abs(agg["by_setup"]["FieldOfView=87|Resolution=2560x1600"]["fov_deg"] - 96.1) < 0.4


def test_leave_one_session_out_scores_each_session_against_the_others():
    ev = _ev([96.0, 95.5, 96.5, 96.2, 95.8, 97.0, 96.4])
    ln = pf.PictureFovLearner()
    m = ln.evaluate(ev, pf.aggregate_fov(ev))
    assert m["loso_n"] == 7 and m["loso_median_abs_err_deg"] < 1.0 and m["loso_within_2sd"] >= 0.8


def test_only_trials_that_began_on_screen_after_a_loading_screen_count():
    tl = [
        {"kind": "state", "state": "loading", "t_ns": 1 * S},
        {"kind": "state", "state": "intro", "t_ns": 10 * S},
        {"kind": "trial", "index": 0, "role": "survivor", "start_ns": 10 * S, "end_ns": 100 * S},
        {"kind": "state", "state": "post_match", "t_ns": 101 * S},
        {"kind": "trial", "index": 1, "role": "survivor", "start_ns": 110 * S, "end_ns": 200 * S},  # spectating
        {"kind": "state", "state": "intro", "t_ns": 110 * S},
        {"kind": "state", "state": "loading", "t_ns": 300 * S},
        {"kind": "trial", "index": 2, "role": "survivor", "start_ns": 320 * S, "end_ns": 400 * S},  # joined late
    ]
    assert pf.swing_starts(tl) == [(0, 10 * S)]


def test_extract_measures_a_drawn_session_and_keeps_no_picture(tmp_path, monkeypatch):
    d = make_session(tmp_path / "rec", "a")
    out = cv2.VideoWriter(str(d / "frames_000.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (W, H))
    for i in range(20):
        out.write(far_frame(96.0, 2.0 * i))
    out.release()
    meta = (d / "meta.json").read_text(encoding="utf-8").replace('{"FieldOfView": "95"}', '{"FieldOfView": "87"}')
    (d / "meta.json").write_text(meta, encoding="utf-8")
    monkeypatch.setattr(pf, "WINDOW_S", (0.0, 2.0))
    monkeypatch.setattr(pf, "MIN_PAIRS", 20)
    tl = [
        {"kind": "state", "state": "loading", "t_ns": -5 * S},
        {"kind": "state", "state": "intro", "t_ns": 0},
        {"kind": "trial", "index": 0, "role": "survivor", "start_ns": 0, "end_ns": 2 * S},
    ]
    store = KnowledgeStore(tmp_path / "know")
    ctx = LearnerContext(store, {"trial_timeline": tl}, store.evidence_dir(pf.NAME, "a"))
    (item,) = pf.PictureFovLearner().extract(SessionData(d), ctx)
    assert item["kind"] == "fov" and abs(item["fov_deg"] - 96.0) <= 0.96
    assert item["setup"] == "FieldOfView=87|Resolution=?" and item["ini_fov_deg"] == 87.0
    assert not any(store.evidence_dir(pf.NAME, "a").iterdir())  # no sidecar, no picture
    assert all(isinstance(v, int | float | str | dict | list | type(None)) for v in item.values())


def test_a_wall_ten_metres_away_is_not_caught_and_reads_too_wide():
    """Why the learner is UNREGISTERED (scripted.md, A2 second round): one depth at a middle distance moves like a turn
    at another focal length - the rotation residual stays small and the field of view reads several degrees too wide."""
    frames = [wall_frame(96.0, -30.0 + 2.0 * i, wall_m=10.0) for i in range(30)]
    res = pf.focal_from_frames(frames)
    assert res["accepted"] >= pf.MIN_PAIRS and res["fov_deg"] > 100.0


def test_the_learner_is_unregistered_and_needs_the_timeline():
    """Not run in the owner's digest: on the 58 measured trials a setup's value moves by 4-8 deg with the pair rule."""
    names = {ln.name for ln in all_learners()}
    assert pf.NAME not in names and pf.LEARNERS == []
    ln = pf.PictureFovLearner()
    assert ln.needs_media and ln.requires == ("trial_timeline",)
