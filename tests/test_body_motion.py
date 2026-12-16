"""Body motion from drawn pictures (no game art): rotation leaves no residual, forward motion expands."""

from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest

from deadbymapper.perception import body_motion as bm

H, W = 90, 160


def _texture(seed: int = 0, size: int = 600) -> np.ndarray:
    import cv2

    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (size // 6, size // 6)).astype(np.uint8)
    img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)
    return cv2.GaussianBlur(img, (3, 3), 0)


def _view(tex: np.ndarray, cx: float, cy: float, scale: float = 1.0, w: int = W, h: int = H) -> np.ndarray:
    """A w x h window of the texture centred at (cx, cy), magnified by ``scale`` around the window's point
    (w / 2, 0.55 h) - the focus of expansion of forward motion."""
    import cv2

    fx, fy = w / 2.0, 0.55 * h
    m = np.array([[1 / scale, 0, cx - fx / scale], [0, 1 / scale, cy - fy / scale]], np.float32)
    return cv2.warpAffine(tex, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REFLECT)


def _cyl(geo: bm.FlowGeometry, tex: np.ndarray, cx: float, cy: float, scale: float = 1.0) -> np.ndarray:
    """A picture in the geometry's cylinder coordinates (its mask and band sizes)."""
    return _view(tex, cx, cy, scale, w=geo.keep.shape[1], h=geo.keep.shape[0])


@pytest.fixture()
def geo() -> bm.FlowGeometry:
    return bm.FlowGeometry(H, W, 95.0)


def test_trial_box_crops_the_letterbox() -> None:
    assert bm.trial_box(720, 1280) == (0, 720)
    assert bm.trial_box(800, 1280) == (40, 760)
    assert bm.trial_box(1080, 2560) == (0, 1080)  # wider than 16:9: nothing to crop


def test_still_picture_has_no_residual(geo: bm.FlowGeometry) -> None:
    tex = _texture()
    c = _cyl(geo, tex, 300, 300)
    f = bm.flow_features(geo, c, c.copy(), 1 / 15)
    assert f.resid < 0.5 and abs(f.vdiv) < 0.5


def test_pure_turn_is_taken_out(geo: bm.FlowGeometry) -> None:
    tex = _texture(1)
    # on the cylinder a camera turn is a uniform horizontal shift of the picture
    a, b = _cyl(geo, tex, 300, 300), _cyl(geo, tex, 306, 300)
    f = bm.flow_features(geo, a, b, 1 / 15)
    assert math.isfinite(f.yaw_deg) and abs(f.yaw_deg) > 1.0
    assert f.resid < 3.0 and abs(f.vdiv) < 3.0


def test_forward_motion_expands(geo: bm.FlowGeometry) -> None:
    tex = _texture(2)
    a, b = _cyl(geo, tex, 300, 300, 1.0), _cyl(geo, tex, 300, 300, 1.06)
    f = bm.flow_features(geo, a, b, 1 / 15)
    turn = bm.flow_features(geo, a, _cyl(geo, tex, 306, 300), 1 / 15)
    assert f.vdiv > 5.0 and f.expansion > 5.0
    assert f.vdiv > 3 * abs(turn.vdiv)
    assert bm.speed_proxy(f) > bm.speed_proxy(turn)


def _feat(**kw: float) -> bm.FlowFeatures:
    base = dict(
        dt_s=1 / 15,
        yaw_deg=0.0,
        yaw_resp=0.9,
        resid=0.0,
        expansion=0.0,
        ground_down=0.0,
        ground_mag=0.0,
        side_mag=0.0,
        texture=9.0,
        vdiv=0.0,
        resid_v=0.0,
        resid_h=0.0,
    )
    base.update(kw)
    return bm.FlowFeatures(**base)  # type: ignore[arg-type]


STILL = _feat()
WALK = _feat(
    resid=25.0, expansion=15.0, ground_down=15.0, ground_mag=30.0, side_mag=25.0, vdiv=12.0, resid_v=12.0, resid_h=15.0
)


def _run(est: bm.BodyMotionEstimator, f: bm.FlowFeatures, keys: bm.KeyState, t0: float, secs: float, **kw: object):
    out = []
    t = t0
    while t < t0 + secs:
        out.append(est.judge(f, int(t * 1e9), keys, **kw))  # type: ignore[arg-type]
        t += 1 / 15
    return out, t


W_KEY = bm.KeyState(forward=True, sprint=True)


def test_keys_held_against_a_still_picture_is_blocked_after_a_while() -> None:
    est = bm.BodyMotionEstimator()
    s, t = _run(est, WALK, W_KEY, 0.0, 2.0)
    assert all(x.moving for x in s[8:]) and s[-1].mode == bm.BodyMode.RUNNING
    s, t = _run(est, STILL, W_KEY, t, 3.0)
    first = next(i for i, x in enumerate(s) if x.mode == bm.BodyMode.BLOCKED)
    assert 0.8 <= first / 15 <= 2.0  # hysteresis: not on the first still frame
    assert not s[-1].moving and s[-1].speed_factor == 0.0
    s, t = _run(est, WALK, W_KEY, t, 1.5)
    assert s[-1].moving and s[-1].mode == bm.BodyMode.RUNNING


def test_no_keys_is_standing_whatever_the_picture() -> None:
    est = bm.BodyMotionEstimator()
    s, _ = _run(est, WALK, bm.KeyState(turn_deg=8.0), 0.0, 1.0)  # turning: the orbit makes parallax
    assert all(x.mode == bm.BodyMode.STANDING and not x.moving for x in s)


def test_hud_status_decides_carried_hooked_interacting() -> None:
    est = bm.BodyMotionEstimator()
    assert est.judge(WALK, 0, W_KEY, status="carried").mode == bm.BodyMode.CARRIED
    assert est.judge(STILL, 10**8, W_KEY, status="hooked").mode == bm.BodyMode.HOOKED
    assert est.judge(STILL, 2 * 10**8, W_KEY, interacting=True).mode == bm.BodyMode.INTERACTING
    s = est.judge(WALK, 3 * 10**8, bm.KeyState(forward=True), status="downed")
    assert s.mode == bm.BodyMode.CRAWLING


def test_dark_picture_never_judges_blocked() -> None:
    est = bm.BodyMotionEstimator()
    dark = _feat(texture=0.5)
    s, _ = _run(est, dark, W_KEY, 0.0, 4.0)
    assert all(x.mode == bm.BodyMode.RUNNING for x in s)
    assert all(x.confidence < 0.2 for x in s)


def test_speed_factor_is_off_until_it_passes_a_held_out_bar() -> None:
    est = bm.BodyMotionEstimator()
    s, _ = _run(est, WALK, W_KEY, 0.0, 8.0)
    assert all(x.speed_factor is None for x in s if x.moving)


def test_speed_factor_needs_a_reference_then_reads_the_gait(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bm, "SPEED_FACTOR_ENABLED", True)
    est = bm.BodyMotionEstimator()
    s, t = _run(est, WALK, W_KEY, 0.0, 1.0)
    assert s[3].speed_factor is None  # no reference yet
    s, t = _run(est, WALK, W_KEY, t, 5.0)
    assert s[-1].speed_factor == pytest.approx(1.0, abs=0.05)
    walking_at_run_speed, t = _run(est, WALK, bm.KeyState(forward=True), t, 2.0)
    assert walking_at_run_speed[-1].speed_factor == pytest.approx(4.0 / 2.26, rel=0.05)
    half = dataclasses.replace(WALK, vdiv=WALK.vdiv / 2)
    slow, _ = _run(est, half, W_KEY, t, 2.0)
    assert slow[-1].speed_factor == pytest.approx(0.5, abs=0.08)
    strafe = est.judge(WALK, int((t + 3) * 1e9), bm.KeyState(left=True, sprint=True))
    assert strafe.speed_factor is None  # the proxy is for forward motion only


def test_event_fields() -> None:
    est = bm.BodyMotionEstimator()
    d = est.judge(STILL, 5, bm.KeyState()).to_event_fields()
    assert d == {"ts_ns": 5, "mode": "standing", "moving": False, "speed_factor": 0.0, "confidence": 0.95}


# ---- the switch that lets the BodyMotion model feed MotionObserved.translating_prob (OFF until a live check)


def test_body_motion_gate_switch_is_off() -> None:
    from deadbymapper.perception import motion_flow as mf

    assert mf.BODY_MOTION_TRANSLATING is False


def _frames(n: int, *, zoom: bool) -> list[np.ndarray]:
    """Full-size 1280 x 720 grey frames: a steady forward move (zoom about the feet) or a still picture."""
    import cv2

    tex = _texture(5, 1200)
    out = []
    for i in range(n):
        v = _view(tex, 600, 600, 1.0 + (0.05 * i if zoom else 0.0), w=320, h=180)
        out.append(cv2.resize(v, (1280, 720), interpolation=cv2.INTER_LINEAR))
    return out


def test_switch_on_takes_translating_prob_from_body_motion(monkeypatch: pytest.MonkeyPatch) -> None:
    from deadbymapper.perception import motion_flow as mf

    monkeypatch.setattr(mf, "BODY_MOTION_TRANSLATING", True)

    def no_old_flow(*_a: object, **_k: object) -> None:
        raise AssertionError("the old two-feature flow must not run when the switch is on")

    monkeypatch.setattr(mf.FlowMotionEstimator, "measure", no_old_flow)
    frames = _frames(8, zoom=True)
    est = mf.FlowMotionEstimator(hfov_deg=95.0)
    ref = bm.BodyMotionEstimator(95.0)
    got, want = [], []
    for i, fr in enumerate(frames):
        ts = 1_000_000_000 + i * 66_666_667
        m = est.update(fr, ts)
        s = ref.update(fr, ts, bm.KeyState())
        if i == 0:
            assert m is None
            continue
        assert m is not None and s is not None
        got.append(m.translating_prob)
        want.append(round(s.translating, 4))
        assert 0.0 <= m.quality <= 1.0
    assert got == want  # the same smoothed picture belief, nothing else mixed in
    est.reset()
    assert est.update(frames[0], 5_000_000_000) is None  # a reset forgets the previous frame


def test_switch_on_reports_the_picture_yaw(monkeypatch: pytest.MonkeyPatch) -> None:
    import cv2

    from deadbymapper.perception import motion_flow as mf

    tex = _texture(6, 1200)
    shots = [cv2.resize(_view(tex, 500 + 4 * i, 600, w=320, h=180), (1280, 720)) for i in range(3)]
    rates = {}
    for on in (False, True):
        monkeypatch.setattr(mf, "BODY_MOTION_TRANSLATING", on)
        est = mf.FlowMotionEstimator(hfov_deg=95.0)
        out = [est.update(s, 1_000_000_000 + i * 100_000_000) for i, s in enumerate(shots)]
        rates[on] = [m.yaw_rate_dps for m in out[1:] if m is not None]
    assert rates[True] and all(r is not None for r in rates[True])
    # the same sign and roughly the same rate as the old estimator (both clockwise-positive)
    for old, new in zip(rates[False], rates[True], strict=True):
        assert old is not None and new is not None
        assert math.copysign(1, old) == math.copysign(1, new)
        assert abs(new - old) <= 0.25 * abs(old) + 1.0
