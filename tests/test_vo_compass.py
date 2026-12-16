"""Manhattan compass on drawn scenes: a grid of wall edges seen at a known yaw and pitch (no game art)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.perception import vo_compass as vc

W, H = 480, 270


def _project(p: np.ndarray, yaw_deg: float, pitch_deg: float, f: float) -> np.ndarray | None:
    """World point (x right, y down, z forward at camera yaw 0) -> image pixel for a camera turned right by
    ``yaw_deg`` and looking down by ``pitch_deg``."""
    a, t = math.radians(yaw_deg), math.radians(pitch_deg)
    # world -> camera: rotate by -yaw about y, then pitch about x
    x, y, z = p
    xc = math.cos(a) * x - math.sin(a) * z
    zc = math.sin(a) * x + math.cos(a) * z
    yc = y
    y2 = math.cos(t) * yc - math.sin(t) * zc
    z2 = math.sin(t) * yc + math.cos(t) * zc
    if z2 <= 0.2:
        return None
    return np.array([f * xc / z2 + (W - 1) / 2, f * y2 / z2 + (H - 1) / 2])


def _scene(yaw_deg: float, pitch_deg: float, hfov: float = 90.0, seed: int = 0) -> np.ndarray:
    import cv2

    f = W / 2 / math.tan(math.radians(hfov) / 2)
    img = np.full((H, W), 40, np.uint8)
    rng = np.random.default_rng(seed)
    segs = []
    # walls of boxes on a grid aligned with the world axes: vertical edges and horizontal edges along x and z
    for _ in range(60):
        cx, cz = rng.uniform(-30, 30), rng.uniform(-30, 30)
        if abs(cx) < 3 and abs(cz) < 3:
            continue
        sx, sz, top = rng.uniform(1, 4), rng.uniform(1, 4), -rng.uniform(1, 4)
        corners = [(cx, cz), (cx + sx, cz), (cx + sx, cz + sz), (cx, cz + sz)]
        for (x0, z0), (x1, z1) in zip(corners, corners[1:] + corners[:1], strict=True):
            for yy in (1.5, top):
                segs.append(((x0, yy, z0), (x1, yy, z1)))
            segs.append(((x0, 1.5, z0), (x0, top, z0)))
    for a, b in segs:
        pa, pb = _project(np.array(a), yaw_deg, pitch_deg, f), _project(np.array(b), yaw_deg, pitch_deg, f)
        if pa is None or pb is None:
            continue
        cv2.line(img, tuple(int(v) for v in pa), tuple(int(v) for v in pb), 220, 2, cv2.LINE_AA)
    return img


def _ang90(d: float) -> float:
    return abs((d + 45.0) % 90.0 - 45.0)


@pytest.mark.parametrize("yaw,pitch", [(0.0, 10.0), (20.0, 12.0), (37.0, 5.0), (65.0, 15.0)])
def test_recovers_yaw_mod_90_and_pitch(yaw: float, pitch: float) -> None:
    img = _scene(yaw, pitch)
    r = vc.manhattan_yaw(img, 90.0, width=W)
    assert r is not None
    # the camera turned right by `yaw`: the world's axis now lies at -yaw relative to the view
    assert _ang90(r.yaw_deg + yaw) <= 2.0, r
    assert abs(r.pitch_deg - pitch) <= 2.0, r
    assert r.margin > 1.2


def test_heading_plus_reading_is_constant_while_turning() -> None:
    psi = []
    for k, yaw in enumerate((5.0, 23.0, 41.0, 58.0, 77.0)):
        r = vc.manhattan_yaw(_scene(yaw, 10.0, seed=k), 90.0, width=W)
        assert r is not None
        psi.append((yaw + r.yaw_deg) % 90.0)
    mean, rlen = vc.circ_mean_mod(np.array(psi))
    assert rlen > 0.99
    assert _ang90(mean) <= 2.0


def test_featureless_picture_gives_none() -> None:
    assert vc.manhattan_yaw(np.full((H, W), 90, np.uint8), 90.0, width=W) is None


def test_letterboxed_frame_is_cropped_to_the_trial_picture() -> None:
    img = _scene(30.0, 10.0)
    import cv2

    big = cv2.resize(img, (1280, 720))
    boxed = np.zeros((800, 1280), np.uint8)
    boxed[40:760] = big  # 16:10 with the game's 16:9 trial picture
    r = vc.manhattan_yaw(boxed, 90.0, width=W)
    assert r is not None and _ang90(r.yaw_deg + 30.0) <= 2.0


def test_circ_mean_mod_period() -> None:
    m, r = vc.circ_mean_mod(np.array([89.0, 1.0, 0.0]))
    assert _ang90(m) < 1.0 and r > 0.99
