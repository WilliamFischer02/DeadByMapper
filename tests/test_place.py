"""Place recognition (perception/place.py) and its learner on scenes DRAWN IN CODE.

A place is a textured 360-degree cylinder panorama; a camera at its centre renders exact pinhole
views at any heading (cv2.remap). A "generator" is a fixed sprite near the screen centre-right in
every frame of a stop (the object the player works on stays put on screen while the camera orbits the
character) - the identical-asset trap. No game art, no recorded frames.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest

from deadbymapper.perception.place import (
    AssetFilter,
    PlaceSignature,
    SignatureBuilder,
    frame_keypoints,
    match_places,
)

W, H = 1280, 720
HFOV = 95.0
PANO_W = 4096  # pixels per 360 degrees
PANO_H = 1200


def panorama(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    p = cv2.GaussianBlur(rng.integers(20, 120, (PANO_H, PANO_W), dtype=np.uint8), (0, 0), 6)
    p = cv2.cvtColor(p, cv2.COLOR_GRAY2BGR)
    for _ in range(900):  # "trees, walls, crates": corners at every bearing
        x, y = int(rng.integers(0, PANO_W - 60)), int(rng.integers(0, PANO_H - 60))
        w, h = int(rng.integers(8, 70)), int(rng.integers(8, 90))
        c = int(rng.integers(0, 255))
        if rng.random() < 0.5:
            cv2.rectangle(p, (x, y), (x + w, y + h), (c, c, c), -1)
        else:
            cv2.circle(p, (x, y), int(rng.integers(4, 20)), (c, 255 - c, c // 2), -1)
    return p


def sprite(seed: int = 99) -> np.ndarray:
    """The identical object at every stop (a 'generator' drawn in code)."""
    rng = np.random.default_rng(seed)
    s = np.full((260, 300, 3), 60, np.uint8)
    for _ in range(45):
        x, y = int(rng.integers(0, 270)), int(rng.integers(0, 230))
        c = int(rng.integers(100, 255))
        cv2.rectangle(s, (x, y), (x + int(rng.integers(6, 30)), y + int(rng.integers(6, 30))), (c, c // 3, c), -1)
    return s


def render(pano: np.ndarray, heading_deg: float, *, obj: np.ndarray | None = None, noise_seed: int = 0) -> np.ndarray:
    f = 0.5 / math.tan(math.radians(HFOV) / 2) * W  # focal in pixels
    xs = np.arange(W, dtype=np.float32) - W / 2 + 0.5
    ys = np.arange(H, dtype=np.float32) - H / 2 + 0.5
    alpha = np.arctan2(xs, f)  # ray azimuth relative to the camera
    r = PANO_W / (2 * math.pi)  # cylinder radius in panorama pixels
    col = ((math.radians(heading_deg) + alpha) * r) % PANO_W
    # pinhole row y at azimuth alpha hits the cylinder at height y * cos(alpha) * r / f
    mx = np.tile(col, (H, 1)).astype(np.float32)
    my = (ys[:, None] * np.cos(alpha)[None, :] * r / f + PANO_H / 2).astype(np.float32)
    img = cv2.remap(pano, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    if obj is not None:
        y0, x0 = int(0.30 * H), int(0.62 * W)
        img[y0 : y0 + obj.shape[0], x0 : x0 + obj.shape[1]] = obj
    rng = np.random.default_rng(noise_seed)
    return np.clip(img.astype(np.int16) + rng.integers(-3, 4, img.shape), 0, 255).astype(np.uint8)


def visit(pano, headings, *, drift: float = 0.0, obj=None, seed: int = 0) -> PlaceSignature:
    """A stop: the camera holds still at each heading for two frames; ``drift`` is added to the
    dead-reckoned heading (what the mouse counts claim) but not to the rendered (true) one."""
    b = SignatureBuilder(hfov_deg=HFOV)
    k = seed
    for h in headings:
        for _ in range(2):
            b.add_frame(render(pano, h, obj=obj, noise_seed=k), h + drift)
            k += 1
    return b.signature()


@pytest.fixture(scope="module")
def panos():
    return [panorama(s) for s in (1, 2, 3)]


def test_keypoints_are_angles_and_skip_the_hud_and_character(panos):
    kp = frame_keypoints(render(panos[0], 0.0), hfov_deg=HFOV)
    assert len(kp) > 200
    assert np.all(np.abs(kp.theta) <= HFOV / 2 + 0.5)
    # nothing from the own-character column below the top third, nor from the portrait column
    f = 0.5 / math.tan(math.radians(HFOV) / 2)
    x = 0.5 + np.tan(np.radians(kp.theta)) * f
    assert not np.any((x > 0.39) & (x < 0.61) & (kp.phi < -2.0))
    assert not np.any((x < 0.21) & (kp.phi < 15.0))


def test_a_revisit_is_the_same_place_and_the_heading_drift_is_measured(panos):
    a = visit(panos[0], [0, 30, 60, 90], seed=0)
    b = visit(panos[0], [10, 40, 70], drift=37.0, seed=50)
    m = match_places(a, b)
    assert m is not None and m.same_place
    assert abs(m.drift_deg - 37.0) <= 1.5
    assert m.confidence > 0.5


def test_a_negative_drift_and_a_partial_overlap(panos):
    a = visit(panos[1], [200, 230, 260], seed=0)
    b = visit(panos[1], [250, 280, 310], drift=-121.0, seed=9)  # only 250 vs 260 overlap well
    m = match_places(a, b)
    assert m.same_place
    assert abs(m.drift_deg + 121.0) <= 1.5


def test_different_places_do_not_match(panos):
    a = visit(panos[0], [0, 40, 80, 120], seed=0)
    b = visit(panos[1], [0, 40, 80, 120], seed=5)
    m = match_places(a, b)
    assert not m.same_place
    assert m.confidence < 0.5


def test_an_identical_asset_at_two_places_is_suppressed_by_the_asset_filter(panos):
    """The 'generator' sits at the same screen spot in every frame of both stops: without the asset
    filter it matches; descriptors learned as an asset from two OTHER places remove it."""
    obj = sprite()
    a = visit(panos[0], [0, 40, 80], obj=obj, seed=0)
    b = visit(panos[1], [0, 40, 80], obj=obj, seed=7)
    raw = match_places(a, b)
    assert raw.inliers >= 10  # the object alone matches
    other1 = visit(panos[2], [0, 40], obj=obj, seed=20)
    other2 = visit(panorama(4), [100, 140], obj=obj, seed=30)
    assets = AssetFilter.learn([other1, other2])
    assert len(assets) >= 10
    m = match_places(assets.strip(a), assets.strip(b))
    assert not m.same_place and m.spread < raw.spread
    # ... and the filter leaves a true revisit recognisable
    c = visit(panos[0], [2, 41], obj=obj, drift=12.0, seed=40)
    m2 = match_places(assets.strip(a), assets.strip(c))
    assert m2.same_place and abs(m2.drift_deg - 12.0) <= 1.5


def test_signature_is_bounded_and_round_trips_without_pixels(panos):
    sig = visit(panos[2], list(range(0, 360, 15)), seed=3)
    assert 0 < len(sig.views) <= 24
    assert all(len(v) <= 300 for v in sig.views)
    arr = sig.to_arrays()
    assert set(arr) == {"heading", "view", "theta", "phi", "desc", "cell"}
    assert arr["desc"].dtype == np.uint8 and arr["desc"].shape[1] == 32
    back = PlaceSignature.from_arrays(arr)
    assert len(back) == len(sig) and len(back.views) == len(sig.views)
    m = match_places(sig, back)
    assert m.same_place and abs(m.drift_deg) <= 0.5
    assert sig.nbytes <= 24 * 300 * 41 + 24 * 4


def test_frames_taken_while_turning_add_no_view(panos):
    b = SignatureBuilder(hfov_deg=HFOV)
    for k, h in enumerate(range(0, 200, 10)):  # 10 degrees between every frame: never still
        b.add_frame(render(panos[0], float(h), noise_seed=k), float(h))
    assert b.signature().views == []


# --------------------------------------------------------------------------- learner
S = 1_000_000_000


def test_place_learner_keeps_signatures_and_finds_the_return_with_its_drift(tmp_path, panos):
    """Three generator stops in one trial: stops 0 and 2 at the same place, stop 1 elsewhere. Between
    stop 0 and stop 2 the mouse counts gain 25 degrees the camera never turned (lost heading)."""
    from deadbymapper.core.events import MouseDelta
    from deadbymapper.learning.learner import LearnerContext
    from deadbymapper.learning.learners.place_signatures import PlaceSignaturesLearner, load_signature
    from deadbymapper.learning.store import KnowledgeStore
    from deadbymapper.localization.localizer import UNCALIBRATED_DEG_PER_COUNT as DPC

    def counts(deg: float) -> int:
        return round(deg / DPC)

    stops = [(10, 19, panos[0]), (25, 34, panos[1]), (40, 49, panos[0])]
    schedule: list[tuple[float, float]] = []  # (t_s, true heading change): look around in 40-degree steps
    events = []
    for t0, _t1, _p in stops:
        for k in (1, 2):
            schedule.append((t0 + 3 * k, 40.0))
            events.append(MouseDelta(ts_ns=(t0 + 3 * k) * S, dx=counts(40.0), dy=0))
        schedule.append((t0 + 9.5, -80.0))  # turn back after the stop
        events.append(MouseDelta(ts_ns=int((t0 + 9.5) * S), dx=counts(-80.0), dy=0))
    events.append(MouseDelta(ts_ns=37 * S, dx=counts(25.0), dy=0))  # counted, never turned on screen
    events.sort(key=lambda e: e.ts_ns)

    class Session:
        id, has_video, game_settings = "s1", True, {"FieldOfView": "95"}

        def __init__(self) -> None:
            self.events = tuple(events)

        def iter_frames(self, a, b, *, every_s=0.0):
            t, k = a, 0
            while t <= b:
                ts = t / S
                pano = next(p for t0, t1, p in stops if t0 <= ts <= t1 + 0.5)
                true_h = sum(d for tt, d in schedule if tt <= ts)
                yield t, render(pano, true_h, noise_seed=k)
                t += int(every_s * S)
                k += 1

    store = KnowledgeStore(tmp_path / "k")
    timeline = [{"kind": "trial", "index": 0, "start_ns": 0, "end_ns": 100 * S, "map_id": "m"}] + [
        {"kind": "interaction", "t0_ns": t0 * S, "t1_ns": t1 * S, "what": "generator", "conf": 0.85}
        for t0, t1, _p in stops
    ]
    ctx = LearnerContext(store=store, session_evidence={"trial_timeline": timeline}, sidecar_dir=tmp_path)
    learner = PlaceSignaturesLearner()
    items = learner.extract(Session(), ctx)
    places = [i for i in items if i["kind"] == "place"]
    assert len(places) == 3 and all(p["file"] and p["views"] >= 2 for p in places)
    assert not places[0]["dpc_learned"]
    sig = load_signature(tmp_path / places[0]["file"])
    assert len(sig) == places[0]["points"]
    matches = {(m["a"], m["b"]): m for m in items if m["kind"] == "place_match"}
    assert matches[(0, 2)]["same"] and abs(matches[(0, 2)]["drift_deg"] - 25.0) <= 2.0
    assert not matches[(0, 1)]["same"] and not matches[(1, 2)]["same"]
    k = learner.aggregate([{**i, "_session": "s1"} for i in items], ctx)
    assert k["places"] == 3 and k["same_place_pairs"] == 1 and k["maps_with_repeat_sessions"] == []
