"""Camera-cut detector (perception/camera_cut.py). Images are drawn here: random rectangles and discs on a
wide canvas, seen through a moving 16:9 window - no game art."""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from deadbymapper.perception.camera_cut import (  # noqa: E402
    CameraCutDetector,
    PairStats,
    aligned_ncc,
    crop_gray,
    is_cut,
)

W, H = 1280, 720
DT = 66_666_667  # 15 fps


def _canvas(seed: int, w: int = 4 * W, h: int = H + 200) -> np.ndarray:
    rng = np.random.default_rng(seed)
    c = np.full((h, w), 80, np.uint8)
    for _ in range(1600):
        x, y = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.rectangle(
            c, (x, y), (x + int(rng.integers(20, 160)), y + int(rng.integers(20, 160))), int(rng.integers(0, 255)), -1
        )
    for _ in range(800):
        cv2.circle(
            c,
            (int(rng.integers(0, w)), int(rng.integers(0, h))),
            int(rng.integers(8, 60)),
            int(rng.integers(0, 255)),
            -1,
        )
    return cv2.GaussianBlur(c, (5, 5), 0)


def _view(canvas: np.ndarray, x: int, y: int = 100) -> np.ndarray:
    return np.ascontiguousarray(canvas[y : y + H, x : x + W])


def _run(frames, counted=None, dts=None, players=True):
    det = CameraCutDetector()
    out = []
    ts = 0
    for k, f in enumerate(frames):
        ts += DT if dts is None else dts[k]
        c = det.update(f, ts, None if counted is None else counted[k], players)
        if c is not None:
            out.append((k, c))
    return out, det


def test_aligned_ncc_explains_a_turn_and_not_a_new_scene():
    a = _canvas(1)
    b = _canvas(2)
    ca, cs = crop_gray(_view(a, 400)), crop_gray(_view(a, 440))  # a 40-px turn at 1280 px = 5 px at 160
    ncc, resp, dx, _dy = aligned_ncc(ca, cs)
    assert ncc > 0.9 and resp > 0.3 and abs(dx + 5) <= 1.0
    ncc2, resp2, _dx2, _dy2 = aligned_ncc(ca, crop_gray(_view(b, 400)))
    assert ncc2 < 0.3 and resp2 < 0.2


def test_a_slow_turn_is_no_cut():
    a = _canvas(3)
    frames = [_view(a, 200 + 24 * k) for k in range(40)]
    cuts, det = _run(frames)
    assert cuts == []
    assert det.last_pair is not None and det.last_pair.ncc > 0.8


def test_one_hard_cut_is_found_once_at_the_first_new_frame():
    a, b = _canvas(4), _canvas(5)
    frames = [_view(a, 300 + 8 * k) for k in range(12)] + [_view(b, 900 + 8 * k) for k in range(12)]
    cuts, _ = _run(frames)
    assert len(cuts) == 1
    k, cut = cuts[0]
    assert k == 14  # reported two frames late (two frames of the new view confirm it) ...
    assert cut.ts_ns == 13 * DT  # ... stamped at the first frame of the new view (frame index 12)
    assert cut.prev_ts_ns == 12 * DT
    assert cut.ncc < 0.35 and cut.before > 0.7 and cut.after > 0.6 and cut.skip_ncc < 0.4


def test_a_single_odd_frame_is_no_cut():
    a, b = _canvas(6), _canvas(7)
    frames = [_view(a, 500) for _ in range(10)] + [_view(b, 500)] + [_view(a, 500) for _ in range(10)]
    cuts, _ = _run(frames)
    assert cuts == []


def test_a_counted_flick_vetoes_the_cut():
    a, b = _canvas(8), _canvas(9)
    frames = [_view(a, 300) for _ in range(8)] + [_view(b, 300) for _ in range(8)]
    counted = [0.0] * 16
    counted[8] = 25.0  # the mouse turned 25 deg between frame 7 and 8
    cuts, _ = _run(frames, counted)
    assert cuts == []
    counted[8] = 1.0
    cuts, _ = _run(frames, counted)
    assert len(cuts) == 1


def test_no_flick_veto_while_the_camera_is_not_the_players():
    # carried / hooked: the mouse does not drive the camera, counts on the cut pair mean nothing
    a, b = _canvas(8), _canvas(9)
    frames = [_view(a, 300) for _ in range(8)] + [_view(b, 300) for _ in range(8)]
    counted = [0.0] * 16
    counted[8] = 25.0
    cuts, _ = _run(frames, counted, players=False)
    assert len(cuts) == 1


def test_one_moving_frame_next_to_the_cut_is_allowed():
    # the hook animation often shakes the frame just before the cut: each side needs ONE explained pair of two
    a, b, c = _canvas(20), _canvas(21), _canvas(22)
    frames = [_view(a, 300) for _ in range(8)] + [_view(c, 700)] + [_view(b, 300) for _ in range(8)]
    cuts, _ = _run(frames)
    assert len(cuts) == 1
    assert cuts[0][1].ts_ns == 9 * DT  # stamped at the first frame unlike the old view (the odd one, index 8)


def test_no_cut_across_a_recording_gap():
    a, b = _canvas(10), _canvas(11)
    frames = [_view(a, 300) for _ in range(8)] + [_view(b, 300) for _ in range(8)]
    dts = [DT] * 16
    dts[8] = 500_000_000
    cuts, _ = _run(frames, dts=dts)
    assert cuts == []


def test_a_brightness_fade_and_a_chase_are_no_cut():
    a = _canvas(12)
    v = _view(a, 600).astype(np.float32)
    fade = [np.clip(v * g, 0, 255).astype(np.uint8) for g in np.linspace(1.0, 0.35, 20)]
    cuts, _ = _run(fade)
    assert cuts == []
    # unrelated pictures every frame (a whip pan / a close fight): never stable on both sides
    chaos = [_view(_canvas(100 + k), 300) for k in range(12)]
    cuts, _ = _run(chaos)
    assert cuts == []


def test_the_rule_on_numbers():
    p = PairStats(ts_ns=1, dt_s=0.07, ncc=0.05, response=0.05, dx=0.0, dy=0.0)
    assert is_cut(0.95, p, 0.1, 0.9)
    assert not is_cut(0.3, p, 0.1, 0.9)  # unstable before
    assert not is_cut(0.95, PairStats(1, 0.07, 0.3, 0.05, 0.0, 0.0), 0.1, 0.6)  # too little contrast
    assert not is_cut(0.95, p, 0.1, 0.4)  # unstable after
    assert not is_cut(0.95, p, 0.6, 0.9)  # the view came back
    assert not is_cut(0.95, PairStats(1, 0.5, 0.05, 0.05, 0.0, 0.0), 0.1, 0.9)  # gap
    assert not is_cut(0.95, PairStats(1, 0.07, 0.05, 0.05, 0.0, 0.0, counted_turn_deg=-8.0), 0.1, 0.9)
    assert is_cut(0.95, PairStats(1, 0.07, 0.05, 0.05, 0.0, 0.0, -8.0, camera_is_players=False), 0.1, 0.9)


def test_a_layout_change_resets_instead_of_comparing_different_sizes():
    a = _canvas(13)
    det = CameraCutDetector()
    det.update(_view(a, 300), DT)
    det.update(_view(a, 300), 2 * DT)
    small = cv2.resize(_view(a, 300), (W, 800))  # 16:10 picture: a different crop shape
    assert det.update(small, 3 * DT) is None  # no comparison across shapes: the detector starts over
    assert det.last_pair is None
    assert det.update(small, 4 * DT) is None
    assert det.last_pair is not None and det.last_pair.ncc > 0.9
