"""Vision lane, round two: gates-powered icon, collapse timer, progress bar, re-hook debounce, exit-gate
inference + learned appearance, cylinder optical flow, digest checkpoints. All images drawn in code."""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from deadbymapper.capture.regions import load_regions
from deadbymapper.core.events import InteractionKind, TrialCue
from deadbymapper.learning.learner import DigestInterrupted, LearnerContext
from deadbymapper.learning.store import KnowledgeStore
from deadbymapper.perception.digits import DigitRead
from deadbymapper.perception.exit_gate import (
    GateModel,
    GateOpeningInference,
    GateSighter,
    Keypoints,
    intersect_harvests,
    orb_keypoints,
    stable_keypoints,
)
from deadbymapper.perception.hud_reader import (
    CollapseBarReader,
    GenCounterReader,
    PortraitTracker,
    collapse_bar_score,
    light_fraction,
)
from deadbymapper.perception.motion_flow import FlowMotionEstimator, coarse_shift, yaw_shift
from deadbymapper.perception.prompt_reader import PromptEntry, PromptInterpreter, progress_bar_score
from deadbymapper.perception.timeline import run_frames

W, H = 1280, 720
S = 1_000_000_000
REG = load_regions()


def _noise(seed: int = 0, lo: int = 25, hi: int = 90) -> np.ndarray:
    rng = np.random.default_rng(seed)
    small = rng.integers(lo, hi, (H // 8, W // 8, 3), dtype=np.uint8)
    return cv2.resize(small, (W, H), interpolation=cv2.INTER_LINEAR)


def _box(name: str) -> tuple[int, int, int, int]:
    return REG[name].to_pixels(W, H)


# --------------------------------------------------------------------------- gates powered icon
def _counter(img: np.ndarray, *, gates: bool) -> None:
    gx, gy, gw, gh = _box("gen_icon")
    ex, ey, ew, eh = _box("gates_icon")
    img[gy - 6 : gy + gh + 6, ex - 6 : gx + gw + 6] = 20
    if gates:  # exit door: a frame with a figure inside
        cv2.rectangle(img, (ex + 3, ey + 3), (ex + ew - 4, ey + eh - 4), (190, 190, 190), 2)
        cv2.line(img, (ex + 8, ey + eh - 8), (ex + ew // 2, ey + 8), (190, 190, 190), 2)
    else:  # generator icon: a solid light blob
        cv2.rectangle(img, (gx + 2, gy + 4), (gx + gw - 2, gy + gh - 4), (190, 190, 190), -1)
        cv2.rectangle(img, (gx + 6, gy + 8), (gx + gw - 6, gy + 11), (60, 60, 60), -1)


class _Digits:
    """Stand-in digit reader: always reads the scripted value."""

    def __init__(self, value: int | None) -> None:
        self.value = value

    def read(self, _crop) -> DigitRead:
        return DigitRead(self.value, 0.9 if self.value is not None else 0.0, "cache")


def test_gates_icon_replaces_the_digit_and_powers_the_gates():
    on, off = _noise(1), _noise(1)
    _counter(on, gates=False)
    _counter(off, gates=True)
    assert light_fraction(REG["gen_icon"].crop(on)) > 0.3
    assert light_fraction(REG["gen_icon"].crop(off)) < 0.05
    assert light_fraction(REG["gates_icon"].crop(off)) >= 0.2
    digits = _Digits(1)
    r = GenCounterReader(REG["gen_counter"], digits, agree=3, gen_icon=REG["gen_icon"], gates_icon=REG["gates_icon"])
    ev = []
    for k in range(4):
        ev += r.update(on, k * S // 4)
    assert r.value == 1
    digits.value = None  # the digit is gone once the gates are powered
    t_first = 10 * S
    for k in range(5):
        ev += r.update(off, t_first + k * S // 4)
    assert r.value == 0
    cues = [e for e in ev if getattr(e, "cue", None) == TrialCue.EXIT_GATES_POWERED]
    assert len(cues) == 1 and cues[0].ts_ns == t_first and cues[0].detail == "exit icon"
    zero = [e for e in ev if getattr(e, "remaining", None) == 0]
    assert zero and zero[0].ts_ns == t_first


def test_gates_icon_needs_the_door_not_just_a_missing_generator_icon():
    blank = _noise(2)
    gx, gy, gw, gh = _box("gen_icon")
    ex, ey, ew, eh = _box("gates_icon")
    blank[gy - 6 : gy + gh + 6, ex - 6 : gx + gw + 6] = 20  # HUD faded: neither icon
    r = GenCounterReader(REG["gen_counter"], _Digits(None), gen_icon=REG["gen_icon"], gates_icon=REG["gates_icon"])
    for k in range(8):
        r.update(blank, k * S)
    assert r.value is None


# --------------------------------------------------------------------------- collapse timer
def _collapse(img: np.ndarray) -> None:
    x, y, w, h = _box("collapse_bar")
    cy = y + h // 2
    cv2.line(img, (x + 5, cy), (x + w - 5, cy), (170, 170, 170), 3)
    cv2.circle(img, (x + 5, cy), 5, (0, 0, 220), -1)


def test_collapse_timer_is_found_once_and_stamped_at_its_first_read():
    plain = _noise(3)
    bar = _noise(3)
    _collapse(bar)
    assert collapse_bar_score(REG["collapse_bar"].crop(plain)) < 0.2
    assert collapse_bar_score(REG["collapse_bar"].crop(bar)) > 0.8
    r = CollapseBarReader(REG["collapse_bar"])
    ev = []
    for k in range(4):
        ev += r.update(plain, k * S)
    for k in range(6):
        ev += r.update(bar, (10 + k) * S)
    assert len(ev) == 1 and ev[0].cue == TrialCue.EXIT_GATE_OPENED and ev[0].ts_ns == 10 * S
    assert r.seen_ns == 10 * S and ev[0].source == "hud"


# --------------------------------------------------------------------------- progress bar
def _progress_bar(img: np.ndarray, fill: float) -> None:
    x0, x1 = round(0.430 * W), round(0.580 * W)
    y0, y1 = round(0.8035 * H), round(0.8115 * H)
    img[y0 - 1 : y1 + 1, x0 - 1 : x1 + 1] = 15
    img[y0:y1, x0:x1] = 55
    img[y0:y1, x0 : x0 + round((x1 - x0) * fill)] = 175
    hx0, hx1 = round(0.405 * W), round(0.420 * W)
    hy0, hy1 = round(0.792 * H), round(0.820 * H)
    cv2.rectangle(img, (hx0 + 2, hy0 + 3), (hx1 - 2, hy1 - 3), (245, 245, 245), -1)  # the "hand"


@pytest.mark.parametrize("fill", [0.05, 0.5, 0.95])
def test_progress_bar_score_finds_the_bar_at_any_fill(fill):
    img = _noise(4, 90, 160)
    assert progress_bar_score(img) < 0.3
    _progress_bar(img, fill)
    assert progress_bar_score(img) > 0.8


def test_visible_bar_keeps_a_running_action_alive_but_never_starts_one():
    it = PromptInterpreter([PromptEntry("REPAIR", "generator", True)], start_frames=2, stop_frames=3)
    ev = []
    ev += it.feed([], 0, progress_visible=False, bar_visible=True)
    assert not ev and it.active is None  # the bar alone starts nothing
    ev += it.feed(["REPAIR"], 1, progress_visible=True)
    ev += it.feed(["REPAIR"], 2, progress_visible=True)
    assert it.active == InteractionKind.GENERATOR
    for t in range(3, 20):  # label unreadable for a long time, bar still on screen
        ev += it.feed([], t, progress_visible=False, bar_visible=True)
    assert it.active == InteractionKind.GENERATOR
    for t in range(20, 23):
        ev += it.feed([], t, progress_visible=False, bar_visible=False)
    assert it.active is None
    assert [e.active for e in ev] == [True, False]


# --------------------------------------------------------------------------- teammate re-hook
def test_a_flickering_teammate_hook_is_counted_once():
    tr = PortraitTracker(agree=1)
    from deadbymapper.perception import hud_reader as hr

    seq = ["healthy", "carried", "hooked", "carried", "hooked", "healthy"]
    out = []
    orig = hr.classify_slot
    try:
        for k, st in enumerate(seq):
            hr.classify_slot = lambda _c, st=st, **_kw: hr.SlotReading(st, 0, 0, 0, 0)
            out += [e for e in tr.update(np.zeros((H, W, 3), np.uint8), k * 3 * S) if hasattr(e, "cue")]
        hooks = [e for e in out if e.cue == TrialCue.SURVIVOR_HOOKED and e.detail == "slot 1"]
        assert len(hooks) == 1
        hr.classify_slot = lambda _c, **_kw: hr.SlotReading("carried", 0, 0, 0, 0)
        tr.update(np.zeros((H, W, 3), np.uint8), 55 * S)
        hr.classify_slot = lambda _c, **_kw: hr.SlotReading("hooked", 0, 0, 0, 0)
        out2 = [e for e in tr.update(np.zeros((H, W, 3), np.uint8), 60 * S) if hasattr(e, "cue")]
        assert any(e.detail == "slot 1" for e in out2)  # a genuine second hook, much later
    finally:
        hr.classify_slot = orig


# --------------------------------------------------------------------------- gate opening inference
def _run_inference(*, gates=True, labelled=False, hold_s=20.0, collapse_after_s=1.5):
    g = GateOpeningInference()
    out = []
    t = 0
    start = 5 * S
    end = start + int(hold_s * S)
    collapse = end + int(collapse_after_s * S) if collapse_after_s is not None else None
    while t < end + 8 * S:
        bar = start <= t <= end
        seen = collapse if collapse is not None and t >= collapse + int(1.5 * S) else None
        out += g.update(t, gates_powered=gates, bar_visible=bar, label_known=labelled, collapse_ns=seen)
        t += S // 2
    return out, start, end


def test_gate_opening_is_inferred_from_bar_powered_gates_and_the_collapse_timer():
    out, start, end = _run_inference()
    assert [(e.kind, e.active) for e in out] == [(InteractionKind.EXIT_GATE, True), (InteractionKind.EXIT_GATE, False)]
    assert out[0].ts_ns == start and abs(out[1].ts_ns - end) <= S // 2
    assert out[0].detail.startswith("inferred") and out[0].confidence == pytest.approx(0.7)


@pytest.mark.parametrize(
    "kw",
    [
        {"gates": False},  # generators left: nothing to open
        {"labelled": True},  # a verified action (heal, totem...) owns the bar
        {"hold_s": 6.0},  # too short for a gate
        {"collapse_after_s": None},  # no collapse timer: not confirmed
        {"collapse_after_s": 15.0},  # timer much later: someone else's gate
    ],
)
def test_gate_opening_is_not_inferred_without_every_condition(kw):
    out, _s, _e = _run_inference(**kw)
    assert out == []


# --------------------------------------------------------------------------- gate appearance
def _gate_pattern(seed: int = 7, size: int = 220) -> np.ndarray:
    """A procedural 'switch box + gate frame' texture (drawn in code, not game art)."""
    rng = np.random.default_rng(seed)
    p = np.full((size, size, 3), 70, np.uint8)
    for _ in range(40):
        x, y = rng.integers(0, size - 30, 2)
        w, h = rng.integers(8, 40, 2)
        c = int(rng.integers(120, 250))
        cv2.rectangle(p, (int(x), int(y)), (int(x + w), int(y + h)), (c, c, c), -1)
    for _ in range(12):
        x, y = rng.integers(10, size - 10, 2)
        cv2.circle(p, (int(x), int(y)), int(rng.integers(3, 9)), (0, 0, int(rng.integers(150, 255))), -1)
    return p


def _scene(bg_seed: int, *, pattern: np.ndarray | None, cx: float = 0.62, cy: float = 0.42, scale: float = 1.0):
    rng = np.random.default_rng(bg_seed)
    img = cv2.GaussianBlur(rng.integers(30, 200, (H, W, 3), dtype=np.uint8), (0, 0), 4)
    for _ in range(60):  # clutter with corners of its own
        x, y = rng.integers(0, W - 40), rng.integers(0, H - 40)
        c = int(rng.integers(0, 255))
        cv2.rectangle(
            img, (int(x), int(y)), (int(x + rng.integers(10, 60)), int(y + rng.integers(10, 60))), (c, c, c), 2
        )
    if pattern is not None:
        p = cv2.resize(pattern, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ph, pw = p.shape[:2]
        x0, y0 = int(cx * W - pw / 2), int(cy * H - ph / 2)
        img[y0 : y0 + ph, x0 : x0 + pw] = p
    return img


def _harvest(bg_seed: int, pattern: np.ndarray) -> Keypoints:
    views = []
    for k in range(6):
        img = _scene(bg_seed, pattern=pattern)
        img = np.clip(img.astype(np.int16) + np.random.default_rng(k).integers(-4, 5, img.shape), 0, 255).astype(
            np.uint8
        )
        views.append(orb_keypoints(img, (0.22, 0.10, 0.78, 0.80)))
    return stable_keypoints(views, min_views=3)


def test_gate_model_needs_two_sessions_and_keeps_only_the_shared_appearance():
    pat = _gate_pattern()
    h1, h2 = _harvest(11, pat), _harvest(12, pat)
    assert len(h1) >= 20 and len(h2) >= 20
    assert intersect_harvests([("s1", "m", h1)]) is None  # one session is never enough
    assert intersect_harvests([("s1", "m", h1), ("s1", "m", h2)]) is None  # same session twice
    model = intersect_harvests([("s1", "map_a", h1), ("s2", "map_b", h2)])
    assert model is not None and model.sessions == ["s1", "s2"]
    # the shared keypoints sit on the pattern, not on either background
    xs = model.kp.pts[:, 0]
    assert np.mean(np.abs(xs - 0.62) < 0.12) > 0.9


def test_gate_sighter_is_silent_without_a_model_and_finds_the_gate_with_bearing_and_range():
    pat = _gate_pattern()
    assert GateSighter([]).update(_scene(1, pattern=pat), 0) == []
    model = intersect_harvests([("s1", "a", _harvest(11, pat)), ("s2", "b", _harvest(12, pat))])
    assert model is not None
    sighter = GateSighter([model], hfov_deg=95.0, period_s=1.0, agree=2)
    # further away (half size) and to the left of the screen centre
    far = _scene(99, pattern=pat, cx=0.30, cy=0.45, scale=0.5)
    out = []
    for k in range(3):
        out += sighter.update(far, k * S)
    assert len(out) == 1 and out[0].kind == "exit_gate"
    f = 0.5 / math.tan(math.radians(95.0) / 2)
    want_bearing = math.degrees(math.atan((0.30 - 0.5) / f))
    assert out[0].bearing_deg == pytest.approx(want_bearing, abs=4.0)
    assert out[0].range_m == pytest.approx(
        model.ref_range_m / 0.5 - 2.5 * math.cos(math.radians(want_bearing)), rel=0.25
    )
    assert out[0].confidence >= 0.5
    # a scene without the gate: nothing, ever
    s2 = GateSighter([model], agree=2)
    none = []
    for k in range(5):
        none += s2.update(_scene(200 + k, pattern=None), k * S)
    assert none == []


def test_gate_model_round_trips_through_arrays():
    kp = Keypoints(np.random.rand(30, 2).astype(np.float32), np.ones(30, np.float32), np.zeros((30, 32), np.uint8))
    m = GateModel.from_arrays(GateModel(kp).to_arrays())
    assert np.allclose(m.kp.pts, kp.pts) and m.kp.desc.shape == (30, 32)


# --------------------------------------------------------------------------- learner contract
def test_gate_appearance_learner_harvests_from_exit_gate_interactions(tmp_path):
    from deadbymapper.learning.learners.gate_appearance import GateAppearanceLearner, load_gate_models

    pat = _gate_pattern()

    class FakeSession:
        def __init__(self, sid: str, bg: int) -> None:
            self.id, self.bg, self.has_video = sid, bg, True
            self.events: list = []  # no mouse data: the whole opening is one window

        def iter_frames(self, a, b, *, every_s=0.0):
            t = a
            k = 0
            while t <= b:
                img = _scene(self.bg, pattern=pat)
                noise = np.random.default_rng(k).integers(-3, 4, img.shape)
                yield t, np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
                t += int(every_s * S)
                k += 1

    store = KnowledgeStore(tmp_path / "k")
    ln = GateAppearanceLearner()
    for sid, bg in (("s1", 11), ("s2", 12)):
        timeline = [
            {"kind": "trial", "start_ns": 0, "end_ns": 100 * S, "map_id": "m"},
            {"kind": "interaction", "t0_ns": 10 * S, "t1_ns": 30 * S, "what": "exit_gate", "conf": 0.7},
            {"kind": "interaction", "t0_ns": 40 * S, "t1_ns": 60 * S, "what": "generator", "conf": 0.8},
        ]
        ctx = LearnerContext(store=store, session_evidence={"trial_timeline": timeline})
        items = ln.extract(FakeSession(sid, bg), ctx)
        assert [i["kind"] for i in items] == ["gate_harvest"] and items[0]["points"] >= 20
        store.write_evidence(ln.name, sid, ln.version, items)
        if sid == "s1":
            k = ln.aggregate(store.evidence(ln.name), ctx)
            assert k["harvests"] == 1 and k["model_points"] == 0 and load_gate_models_ok(store) == []
    k = ln.aggregate(store.evidence(ln.name), LearnerContext(store=store))
    store.write_section(ln.name, k)
    assert k["sessions"] == 2 and k["model_points"] >= 20
    models = load_gate_models(store)
    assert len(models) == 1 and len(models[0].kp) == k["model_points"]
    assert ln.describe(k) and ln.level(k) == 1.0


def load_gate_models_ok(store):
    from deadbymapper.learning.learners.gate_appearance import load_gate_models

    return load_gate_models(store)


def test_learner_extract_yields_to_a_starting_trial(tmp_path):
    from deadbymapper.learning.learners.gate_appearance import GateAppearanceLearner

    class FakeSession:
        id, has_video = "s", True
        events = ()

        def iter_frames(self, a, b, *, every_s=0.0):
            for k in range(100):
                yield a + k * S, np.zeros((H, W, 3), np.uint8)

    timeline = [{"kind": "interaction", "t0_ns": 0, "t1_ns": 30 * S, "what": "exit_gate"}]
    ctx = LearnerContext(
        store=KnowledgeStore(tmp_path / "k"), session_evidence={"trial_timeline": timeline}, should_stop=lambda: True
    )
    with pytest.raises(DigestInterrupted):
        GateAppearanceLearner().extract(FakeSession(), ctx)


def test_run_frames_calls_the_checkpoint_and_can_be_interrupted():
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from deadbymapper.world.map_registry import MapRegistry

    calls = []

    def cp():
        calls.append(1)
        if len(calls) >= 3:
            raise DigestInterrupted

    p = PerceptionPipeline(MapRegistry.load(), None, heart_enabled=False)
    frames = ((k * S, _noise(k)) for k in range(10))
    with pytest.raises(DigestInterrupted):
        run_frames(frames, p, checkpoint=cp, checkpoint_s=0.0)
    assert len(calls) == 3  # once per frame here (checkpoint_s=0), stopped at the third


# --------------------------------------------------------------------------- optical flow
F_PANO = 600.0  # panorama focal (px per radian)


def _panorama(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w = int(2 * math.pi * F_PANO)
    base = rng.integers(0, 255, (60, w // 8), dtype=np.uint8)
    pano = cv2.resize(base, (w, 480), interpolation=cv2.INTER_CUBIC)
    return pano


def _view(pano: np.ndarray, yaw_deg: float, *, w: int = 640, h: int = 360, hfov: float = 95.0) -> np.ndarray:
    """A pinhole view of a cylindrical panorama at camera yaw ``yaw_deg`` (pure rotation)."""
    f = w / 2 / math.tan(math.radians(hfov) / 2)
    xs = (np.arange(w) - (w - 1) / 2) / f
    ys = (np.arange(h) - (h - 1) / 2) / f
    xx, yy = np.meshgrid(xs, ys)
    phi = np.arctan(xx) + math.radians(yaw_deg)
    u = (phi * F_PANO) % pano.shape[1]
    v = yy / np.sqrt(1 + xx * xx) * F_PANO + pano.shape[0] / 2
    img = cv2.remap(pano, u.astype(np.float32), v.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def _run_flow(frames, dt_ns=100_000_000):
    est = FlowMotionEstimator(hfov_deg=95.0)
    out = []
    for k, f in enumerate(frames):
        m = est.update(f, k * dt_ns)
        if m is not None:
            out.append(m)
    return out


def test_flow_measures_pure_yaw_exactly_and_calls_it_not_translating():
    pano = _panorama()
    for step in (2.0, 8.0, -18.0):  # 20, 80 and 180 deg/s at 10 Hz
        out = _run_flow([_view(pano, k * step) for k in range(4)])
        assert out
        for m in out:
            assert m.yaw_rate_dps == pytest.approx(step * 10, rel=0.08, abs=3.0)
            assert m.translating_prob < 0.5


def test_flow_still_and_forward_motion():
    pano = _panorama(1)
    still = _run_flow([_view(pano, 10.0)] * 4)
    assert all(m.translating_prob < 0.2 and abs(m.yaw_rate_dps or 0.0) < 2.0 for m in still)
    # Moving forward: the picture expands about the centre. On raw noise (nothing like a game picture) the
    # model only has to come out on the moving side; on a picture with the game's softness it has to be sure.
    noise = _view(pano, 10.0)
    for base, sure in ((noise, 0.6), (cv2.GaussianBlur(noise, (0, 0), 6), 0.8)):
        zoomed = []
        for k in range(4):
            s = 1.0 + 0.05 * k
            M = cv2.getRotationMatrix2D((base.shape[1] / 2, base.shape[0] * 0.55), 0, s)
            zoomed.append(cv2.warpAffine(base, M, (base.shape[1], base.shape[0]), borderMode=cv2.BORDER_REFLECT))
        fwd = _run_flow(zoomed)
        assert fwd and all(m.translating_prob > sure for m in fwd)


def test_flow_skips_gaps_and_low_texture_is_uninformative():
    est = FlowMotionEstimator()
    img = _view(_panorama(2), 0.0)
    assert est.update(img, 0) is None
    assert est.update(img, 2 * S) is None  # a 2 s gap is not one motion step
    flat = np.full((H, W, 3), 40, np.uint8)
    est.update(flat, 3 * S)
    m = est.update(flat, 3 * S + 100_000_000)
    assert m is not None and m.quality < 0.2 and abs(m.translating_prob - 0.5) < 0.1


def test_coarse_shift_recovers_large_shifts():
    rng = np.random.default_rng(5)
    band = cv2.GaussianBlur(rng.random((30, 700)).astype(np.float32) * 255, (0, 0), 1.5)
    for d in (-120, -40, 0, 60, 125):  # up to 62 % of the 200 px band
        a = band[:, 250:450]
        b = band[:, 250 - d : 450 - d]
        got, r = coarse_shift(a, b)
        assert got == d and r > 0.6
        sx, resp = yaw_shift(a, b)
        assert sx == pytest.approx(d, abs=1.0) and resp > 0.3


def test_pipeline_publishes_motion_only_on_trial_frames(tmp_path):
    from deadbymapper.core.events import MotionObserved
    from deadbymapper.perception.pipeline import PerceptionPipeline
    from deadbymapper.perception.screen_features import PERK_CENTRES, PERK_HALF_DIAG_H
    from deadbymapper.world.map_registry import MapRegistry

    def hud(k: int) -> np.ndarray:
        img = cv2.resize(_view(_panorama(3), 3.0 * k, w=W, h=H), (W, H))
        half = round(PERK_HALF_DIAG_H * H)
        for fx, fy in PERK_CENTRES:
            cx, cy = round(fx * W), round(fy * H)
            for r, colour in ((half + 9, (8, 8, 8)), (half, (150, 60, 140))):
                pts = np.array([(cx, cy - r), (cx + r, cy), (cx, cy + r), (cx - r, cy)], np.int32)
                cv2.fillPoly(img, [pts], colour)
            cv2.line(img, (cx - 10, cy), (cx + 10, cy), (240, 240, 240), 3)
        return img

    p = PerceptionPipeline(MapRegistry.load(), None, heart_enabled=False)
    motions = []
    for k in range(5):
        r = p.process(hud(k), k * 100_000_000)
        motions += [e for e in r.events if isinstance(e, MotionObserved)]
    assert len(motions) >= 3
    assert all(m.yaw_rate_dps is not None and m.yaw_rate_dps == pytest.approx(30.0, abs=6.0) for m in motions)


def test_regions_for_round_two_exist_and_are_calibrated():
    raw = load_regions(Path(__file__).resolve().parent.parent / "data/game/hud_regions.default.json")
    for name in ("gen_icon", "gates_icon", "collapse_bar"):
        assert name in raw and raw[name].calibrated


def test_perception_service_passes_fov_and_learned_gate_models():
    from deadbymapper.capture.base import FrameMailbox
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.perception.ocr import NullOcr
    from deadbymapper.perception.service import PerceptionService
    from deadbymapper.world.map_registry import MapRegistry

    kp = Keypoints(np.random.rand(30, 2).astype(np.float32), np.ones(30, np.float32), np.zeros((30, 32), np.uint8))
    models: list[GateModel] = []
    svc = PerceptionService(
        EventBus(),
        ManualClock(),
        FrameMailbox(),
        MapRegistry.load(),
        ocr_factory=NullOcr,
        hfov_deg=100.0,
        gate_models=lambda: list(models),
    )
    svc.step(_noise(0), 0)
    assert svc.pipeline is not None and svc.pipeline.flow is not None
    assert svc.pipeline.flow.hfov == 100.0 and not svc.pipeline.gate_sighter.active
    models.append(GateModel(kp))
    assert svc.reload_gate_models() == 1 and svc.pipeline.gate_sighter.active
