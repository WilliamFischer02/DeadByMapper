"""Live scan (M17): flat-floor projection, the masks, the floor memory's two-view rule, the engine's gating."""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from deadbymapper.perception import scan_ground as sg
from deadbymapper.perception.view_scan import ViewCamera
from deadbymapper.ui.scan.engine import ScanEngine, ScanInputs
from test_ui_smoke import qt  # noqa: F401 - the fixture

CAM = ViewCamera(hfov_deg=87.0)
W, H = sg.WORK_W, int(round(sg.WORK_W * 9 / 16))


def floor_picture(cam: ViewCamera, fn, w: int = W, h: int = H) -> np.ndarray:
    """Render a flat floor with the known camera: fn(right_m, forward_from_player_m) -> BGR per pixel."""
    f = w / 2 / math.tan(math.radians(cam.hfov_deg) / 2)
    p = math.radians(cam.pitch_deg)
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    xc, yc = (uu + 0.5 - w / 2) / f, (vv + 0.5 - h / 2) / f
    down = yc * math.cos(p) + math.sin(p)
    img = np.zeros((h, w, 3), np.uint8)
    ok = down > 1e-3
    t = np.where(ok, cam.height_m / np.where(ok, down, 1), 0)
    fwd = t * (math.cos(p) - yc * math.sin(p)) - cam.arm_m
    right = t * xc
    img[ok] = fn(right[ok], fwd[ok])
    return img


def checker(right, fwd):
    on = ((np.floor(right) + np.floor(fwd)) % 2).astype(bool)
    out = np.zeros((*right.shape, 3), np.uint8)
    out[on] = (230, 230, 230)
    out[~on] = (30, 30, 30)
    return out


def coords(right, fwd):
    # encode the floor point in the colour: B = right, G = forward (0.1 m per level)
    out = np.zeros((*right.shape, 3), np.uint8)
    out[:, 0] = np.clip(np.round(right * 10 + 128), 0, 255)
    out[:, 1] = np.clip(np.round(fwd * 10 + 60), 0, 255)
    out[:, 2] = 200
    return out


def test_floor_comes_back_where_it_was():
    pic = floor_picture(CAM, coords)
    proj = sg.GroundProjector(CAM)
    col, ok = proj.patch(pic)
    rr, cc = np.nonzero(ok)
    r_m, f_m = sg.patch_rf(rr.astype(np.float32), cc.astype(np.float32))
    got_r = (col[rr, cc, 0].astype(float) - 128) / 10
    got_f = (col[rr, cc, 1].astype(float) - 60) / 10
    sel = np.abs(r_m) < 11.5  # inside the encodable range
    assert ok.sum() > 1500
    err = np.hypot(got_r - r_m, got_f - f_m)[sel]
    assert np.median(err) < 0.1
    assert np.percentile(err, 95) < 0.25


def test_checkerboard_squares_stay_square():
    pic = floor_picture(CAM, checker)
    col, ok = sg.GroundProjector(CAM).patch(pic)
    on = col[..., 0] > 128
    # along a row at 3 m ahead and a column 3 m to the right: the run lengths between colour changes are 1 m
    r_row = int(round((sg.PATCH_F_M[1] - 3.0) / sg.CELL_M))
    c_col = int(round((sg.PATCH_R_M + 3.0) / sg.CELL_M))

    def runs(line, valid):
        idx = np.nonzero(valid[1:] & valid[:-1] & (line[1:] != line[:-1]))[0]
        return np.diff(idx) * sg.CELL_M

    across = runs(on[r_row], ok[r_row])
    along = runs(on[:, c_col], ok[:, c_col])
    assert len(across) >= 3 and len(along) >= 3  # (the own-character mask cuts the row)
    assert abs(np.median(across) - 1.0) < 0.08  # one cell is 0.15 m
    assert abs(np.median(along) - 1.0) < 0.08


def test_masks_never_reach_the_output():
    # paint ONLY the HUD / name boxes: nothing of that colour may come out (the own character is the card, below)
    pic = np.full((H, W, 3), 40, np.uint8)
    hidden = sg.usable_mask(H, W, sg.HIDDEN_BOXES[1:]) == 0
    pic[hidden] = (0, 0, 255)
    r = sg.ScanRenderer(CAM)
    for k in range(3):
        fr = r.render(pic, 0.0, 0.0, 0.0, float(k * 2), (400, 250))
        red = (fr.rgb[..., 0] > 200) & (fr.rgb[..., 2] < 60)
        assert not red.any()
    col, ok = r.proj.patch(pic)
    assert not ((col[..., 2] > 200) & ok).any()
    assert not (r.memory.conf_ok & (r.memory.conf[..., 2] > 200)).any()


def test_the_own_character_is_a_card_from_the_current_frame_only():
    # rule 4 as changed 2026-12-17: the own-character box is drawn from the current frame at the player's place,
    # never into the floor or the memory, and gone with the frame
    pic = np.full((H, W, 3), 40, np.uint8)
    box = sg.usable_mask(H, W, sg.HIDDEN_BOXES[:1]) == 0
    pic[box] = (0, 0, 255)
    r = sg.ScanRenderer(CAM)
    for k in range(12):
        fr = r.render(pic, 0.0, 0.0, (0.0, 35.0, -35.0)[k % 3], 0.6 * k, (400, 250))
    red = (fr.rgb[..., 0] > 200) & (fr.rgb[..., 2] < 60)
    assert red.sum() > 1000  # drawn now, standing round the player
    ys, xs = np.nonzero(red)
    pu, pv = r.player_px(400, 250)
    assert xs.min() < pu < xs.max() and ys.min() < pv
    col, ok = r.proj.patch(pic)
    assert not ((col[..., 2] > 200) & ok).any()  # not floor
    assert not (r.memory.conf_ok & (r.memory.conf[..., 2] > 60)).any()  # not remembered
    fr = r.render(None, 0.0, 0.0, 0.0, 9.0, (400, 250))
    assert not ((fr.rgb[..., 0] > 200) & (fr.rgb[..., 2] < 60)).any()  # gone with the frame


def test_name_rects_are_blacked_before_anything():
    big = np.full((800, 1280, 3), 90, np.uint8)
    pic = sg.trial_picture(big, ((0.0, 0.3, 0.3, 0.4),))
    assert pic.shape == (360, 640, 3)  # the 16:10 letterbox cut to 16:9
    # the name box sits at client rows 240..560 -> picture rows (240-40)/720*360 .. ; left 30 %
    assert (pic[110:250, :180] == 0).all()
    assert big.min() == 90  # the caller's frame is not changed


def test_ground_depth_contract():
    d = sg.GroundSource().depth(np.zeros((H, W, 3), np.uint8), 5, CAM)
    assert d is not None and d.source == "ground" and not d.metric and d.ts_ns == 5
    assert d.depth_m.dtype == np.float32 and d.depth_m.shape == (H, W)
    assert np.isnan(d.depth_m[: H // 3]).all()  # above the floor limit: unknown, never a guess
    assert np.isnan(d.depth_m[sg.usable_mask(H, W) == 0]).all()
    assert np.nanmax(d.depth_m) < 13.0


# ---- engine gating
class Clock:
    def __init__(self) -> None:
        self.t = 10_000_000_000

    def __call__(self) -> int:
        return self.t


def make_engine(frames=None):
    clk = Clock()
    pic = floor_picture(CAM, lambda r, f: np.full((*r.shape, 3), (60, 90, 120), np.uint8), 1280, 720)
    calls = {"n": 0}

    def get():
        calls["n"] += 1
        return (clk.t, pic) if frames is None else frames()

    eng = ScanEngine(get, lambda w, h: ((0.0, 0.3, 0.26, 0.42),), CAM, now_ns=clk)
    return eng, clk, calls


def test_no_work_when_hidden_or_not_in_trial():
    eng, clk, calls = make_engine()
    eng.set_inputs(ScanInputs(active=False, keep=True, context=1, pose=(0, 0, 0)))
    assert not eng.step() and calls["n"] == 0
    eng.set_inputs(ScanInputs(active=True, keep=False, context=1, pose=(0, 0, 0)))
    assert not eng.step() and calls["n"] == 0
    assert eng._thread is None  # no thread ever started
    eng.stop()


def test_memory_dropped_on_trial_end_context_change_and_switch_off():
    for end in (
        ScanInputs(active=False, keep=False),  # trial over / switched off / not own trial
        ScanInputs(active=True, keep=True, context=2, pose=(0, 0, 0)),  # map cleared / new segment
    ):
        eng, clk, _ = make_engine()
        eng._thread = object()  # keep the test synchronous: no worker thread
        for k in range(10):
            eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, (0.0, 35.0, -35.0)[k % 3])))
            clk.t += 600_000_000
            assert eng.step()
        assert eng.remembered_cells > 0 and eng.latest()[1] is not None
        eng.set_inputs(end)
        assert eng.remembered_cells == 0
        if not end.keep:
            assert eng.latest()[1] is None
        eng._thread = None


def test_stale_frame_is_not_drawn():
    eng, clk, _ = make_engine()
    eng._thread = object()
    pic = floor_picture(CAM, checker, 1280, 720)
    eng._frames = lambda: (clk.t - 2_000_000_000, pic)  # 2 s old: older than MAX_AGE_S
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, 0)))
    assert not eng.step()
    eng._thread = None


def test_unknown_name_regions_fail_closed():
    clk = Clock()
    pic = floor_picture(CAM, checker, 1280, 720)
    eng = ScanEngine(lambda: (clk.t, pic), lambda w, h: (), CAM, now_ns=clk)
    eng._thread = object()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, 0)))
    assert not eng.step()
    eng._thread = None


def test_nothing_written_or_published(tmp_path, monkeypatch):
    import builtins

    opened = []
    real_open = builtins.open
    monkeypatch.setattr(builtins, "open", lambda *a, **k: opened.append(a) or real_open(*a, **k))
    eng, clk, _ = make_engine()
    eng._thread = object()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, 0)))
    for _ in range(3):
        clk.t += 500_000_000
        eng.step()
    assert opened == []
    eng._thread = None


@pytest.mark.parametrize("size", [(400, 250), (640, 400)])
def test_view_cost_is_small(size):
    import time

    r = sg.ScanRenderer(CAM)
    pic = floor_picture(CAM, checker)
    r.render(pic, 0, 0, 0, 0.0, size)
    took = []
    for k in range(10):
        t0 = time.perf_counter()
        r.render(pic, 0.1 * k, 0, 3.0 * k, 0.2 * k, size)
        took.append(time.perf_counter() - t0)
    # The quickest of ten is the render's own cost. The mean was 22-25 ms alone on the laptop against this bound and
    # failed in a full run next to a digest (2026-12-19): a test must not pass or fail with what else the machine does.
    assert min(took) < 0.03, took  # MEASURED numbers are in the report


def test_drawing_keeps_the_items_aspect():
    from deadbymapper.ui.scan.engine import SIZE_MAX, fit_size

    for size in ((846, 222), (1400, 500), (300, 200), (2400, 1300)):
        w, h = fit_size(size)
        assert w <= SIZE_MAX[0] and h <= SIZE_MAX[1]
        assert abs(w / h - size[0] / size[1]) / (size[0] / size[1]) < 0.02


def test_no_picture_stays_when_paused_or_stale():
    eng, clk, _ = make_engine()
    eng._thread = object()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=None))
    assert eng.step() and eng.latest()[1] is not None
    eng.set_inputs(ScanInputs(active=False, keep=True, context=1, pose=None))  # downed / page hidden
    assert eng.latest()[1] is None
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=None))
    assert eng.step()
    t_last, pic = eng._frames()
    eng._frames = lambda: (t_last, pic)  # frames stop coming
    clk.t += 2_000_000_000  # the picture is too old now, and no memory (no pose) to draw instead
    assert not eng.step() and eng.latest()[1] is None
    eng._thread = None


def world_picture(cam, px, py, heading, posts=(), flats=(), w=W, h=H):
    """Ray-trace a 1 m checkerboard floor in the ROUTE frame and upright posts ((x, y, radius, height, bgr)) from the
    camera behind the player at (px, py) looking along ``heading``."""
    f = w / 2 / math.tan(math.radians(cam.hfov_deg) / 2)
    p, hd = math.radians(cam.pitch_deg), math.radians(heading)
    fwd, right = np.array([math.sin(hd), -math.cos(hd)]), np.array([math.cos(hd), math.sin(hd)])
    cpos = np.array([px, py]) - cam.arm_m * fwd
    vv, uu = np.mgrid[0:h, 0:w].astype(np.float64)
    xc, yc = (uu + 0.5 - w / 2) / f, (vv + 0.5 - h / 2) / f
    hor_f = math.cos(p) - yc * math.sin(p)
    dx, dy = xc * right[0] + hor_f * fwd[0], xc * right[1] + hor_f * fwd[1]
    up = -(yc * math.cos(p) + math.sin(p))
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(up < -1e-6, cam.height_m / -up, np.inf)
    wx, wy = cpos[0] + tf * dx, cpos[1] + tf * dy
    on = ((np.floor(np.nan_to_num(wx)) + np.floor(np.nan_to_num(wy))) % 2).astype(bool)
    img = np.zeros((h, w, 3), np.uint8)
    img[on & np.isfinite(tf)] = (95, 120, 100)  # ground with texture (1 m squares), not a contrast test chart
    img[~on & np.isfinite(tf)] = (70, 95, 75)
    for x0, y0, x1, y1, bgr in flats:  # things lying on the floor (a survivor, a stain)
        img[np.isfinite(tf) & (wx >= x0) & (wx <= x1) & (wy >= y0) & (wy <= y1)] = bgr
    for x0, y0, r, ht, bgr in posts:
        ox, oy = cpos[0] - x0, cpos[1] - y0
        a = dx * dx + dy * dy
        b = 2 * (ox * dx + oy * dy)
        c = ox * ox + oy * oy - r * r
        disc = b * b - 4 * a * c
        with np.errstate(invalid="ignore"):
            t = (-b - np.sqrt(np.maximum(disc, 0))) / (2 * a)
        z = cam.height_m + t * up
        hit = (disc >= 0) & (t > 0) & (t < tf) & (z >= 0) & (z <= ht)
        img[hit] = bgr
    return img


POST = (2.2, -7.0, 0.2, 1.8, (0, 0, 255))  # a 1.8 m red post beside the way ahead


def test_mailbox_peek_does_not_count_as_a_read():
    from deadbymapper.capture.base import FrameMailbox
    from deadbymapper.capture.frame import Frame

    mb = FrameMailbox()
    assert mb.peek() is None
    mb.put(Frame(5, np.zeros((2, 2, 3), np.uint8)))
    assert mb.peek() is not None and mb.peek().ts_ns == 5
    assert mb.reads == 0
    assert mb.latest() is not None and mb.reads == 1


# ---- B1: what the floor memory may keep. Measure: the memory WITH the thing against the same views WITHOUT it; in no
# remembered cell may the two differ by more than RECOGNISABLE (L2 over BGR, 0..441), and no cell keeps a hue.
RECOGNISABLE = 30.0
FIGURE = (1.5, -5.0, 0.25, 1.75, (30, 30, 200))  # a standing figure in a red coat


def _remember(views, posts=(), flats=()):
    proj = sg.GroundProjector(CAM)
    mem = sg.FloorMemory()
    for t, px, py, hd in views:
        col, ok = proj.patch(world_picture(CAM, px, py, hd, posts, flats))
        mem.update(col, ok, px, py, hd, t, CAM.arm_m)
    mem._rebuild(views[-1][0])
    return mem


def _worst(views, posts=(), flats=()):
    with_it, clean = _remember(views, posts, flats), _remember(views)
    both = with_it.conf_ok & clean.conf_ok
    d = np.linalg.norm(with_it.conf.astype(float) - clean.conf.astype(float), axis=2)
    only = with_it.conf_ok & ~clean.conf_ok  # remembered only because the thing was there: must not happen
    grey = with_it.conf.astype(float)
    hue = np.abs(grey - grey.mean(axis=2, keepdims=True)).max(axis=2)
    return (
        (float(d[both].max()) if both.any() else 0.0),
        int(only.sum()),
        float(hue[with_it.conf_ok].max(initial=0)),
        with_it,
    )


CIRCLE = [(0.6 * k, 0.0, 0.0, (30.0 * k) % 360) for k in range(24)]  # the camera circles the player (14 s)
LOOK_WALK = [(0.6 * k, 0.0, -0.4 * k, (0.0, 30.0, -30.0)[k % 3]) for k in range(20)]


def test_a_still_figure_seen_by_a_still_camera_is_never_remembered():
    mem = _remember([(float(k), 0.0, 0.0, 0.0) for k in range(12)], posts=(FIGURE,))
    assert mem.cells == 0


def test_a_still_figure_with_the_camera_circling_is_not_recognisable():
    worst, only, hue, mem = _worst(CIRCLE, posts=(FIGURE,))
    assert mem.cells > 20
    assert worst <= RECOGNISABLE and hue <= sg.SAT_MAX + 2, (worst, hue)


def test_a_lying_figure_is_not_recognisable():
    lying = ((1.0, -6.0, 2.7, -5.5, (25, 25, 25)),)  # dark, 1.7 x 0.5 m, on the floor
    worst, only, hue, mem = _worst(LOOK_WALK, flats=lying)
    assert mem.cells > 20
    assert worst <= RECOGNISABLE, worst


def test_a_red_stain_that_stays_put_keeps_no_colour():
    stain = ((1.0, -6.0, 2.0, -5.0, (20, 20, 220)),)
    worst, only, hue, mem = _worst(LOOK_WALK, flats=stain)
    assert hue <= sg.SAT_MAX + 2 and worst <= RECOGNISABLE, (hue, worst)


def test_walking_straight_at_a_figure_leaves_no_smear():
    straight = [(0.6 * k, 0.0, -0.5 * k, 0.0) for k in range(12)]
    worst, only, hue, mem = _worst(straight, posts=((0.0, -9.0, 0.25, 1.75, (30, 30, 200)),))
    assert only == 0 and worst <= RECOGNISABLE, (only, worst)


def test_a_cell_not_seen_again_fades_out():
    mem = _remember(LOOK_WALK)
    assert mem.cells > 20
    mem._rebuild(LOOK_WALK[-1][0] + sg.FADE_S + 1.0)
    assert mem.cells == 0


# ---- F1 / F2: whose trial, whose camera, which screen
def _mm():
    from deadbymapper.core.bus import EventBus
    from deadbymapper.core.clock import ManualClock
    from deadbymapper.world.map_registry import MapRegistry
    from deadbymapper.world.match_model import MatchModel

    bus = EventBus(synchronous=True)
    model = MatchModel(MapRegistry.load(), ManualClock())
    model.attach(bus)
    return model, bus


def test_only_a_trial_that_began_on_screen_counts():
    from deadbymapper.core.events import MatchState, MatchStateChanged, Role, ScreenObserved

    model, bus = _mm()
    bus.publish(MatchStateChanged(ts_ns=0, state=MatchState.IN_MATCH, role=Role.SURVIVOR))  # found running
    assert model.snapshot().began_on_screen is False
    bus.publish(MatchStateChanged(ts_ns=1, state=MatchState.LOADING))
    assert model.snapshot().began_on_screen is False
    bus.publish(MatchStateChanged(ts_ns=2, state=MatchState.IN_MATCH, role=Role.SURVIVOR))
    assert model.snapshot().began_on_screen is True
    bus.publish(ScreenObserved(ts_ns=3, screen="in_match_survivor", menu_overlay=True))
    assert model.snapshot().screen == "menu"
    bus.publish(MatchStateChanged(ts_ns=4, state=MatchState.POST_MATCH))
    assert model.snapshot().began_on_screen is False
    bus.publish(MatchStateChanged(ts_ns=5, state=MatchState.LOADING))
    bus.publish(MatchStateChanged(ts_ns=6, state=MatchState.IN_MATCH, role=Role.SURVIVOR, manual=True))
    assert model.snapshot().began_on_screen is False  # started by hand: not proven


def test_control_draws_only_the_own_survivor_trial_on_its_own_screen():
    from types import SimpleNamespace

    from deadbymapper.core.events import PlayerStatus, Role
    from deadbymapper.ui.scan.control import ScanControl

    app = SimpleNamespace(settings=SimpleNamespace(ui=SimpleNamespace(scan_view="on", palette="okabe_ito")))
    ctl = ScanControl(app)
    ctl.shown = True
    ok = dict(
        own_trial=True,
        began_on_screen=True,
        role=Role.SURVIVOR,
        screen="in_match_survivor",
        player_status=PlayerStatus.HEALTHY,
        pose=None,
        map=None,
        segment=0,
        active_interaction=None,
    )
    for bad in (
        dict(began_on_screen=False),
        dict(role=Role.KILLER),
        dict(screen="menu"),
        dict(screen="tally"),
        dict(own_trial=False),
        dict(player_status=PlayerStatus.DOWNED),
    ):
        view, _ = ctl.tick(SimpleNamespace(**{**ok, **bad}), "match")
        assert ctl.engine is None and view["seq"] == 0, bad  # nothing started, nothing drawn


def test_the_qt_thread_never_waits_for_a_render_and_a_drop_still_wins():
    eng, clk, _ = make_engine()
    eng._thread = object()
    for k in range(8):
        eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, (0.0, 35.0, -35.0)[k % 3])))
        clk.t += 600_000_000
        eng.step()
    eng._rlock.acquire()  # the worker is in the middle of a render
    try:
        t0 = time.perf_counter()
        eng.set_inputs(ScanInputs(active=False, keep=False))
        assert time.perf_counter() - t0 < 0.05 and eng.remembered_cells == 0 and eng.latest()[1] is None
    finally:
        eng._rlock.release()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=2, pose=(0, 0, 0)))
    eng.step()  # the worker pays the owed clear before anything else
    assert eng._renderer.memory.cells == 0
    eng._thread = None


def test_a_failure_is_latched_for_its_context():
    eng, clk, _ = make_engine()
    eng._thread = object()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, 0, 0)))
    eng._failed = 1
    assert not eng.step()
    eng.set_inputs(ScanInputs(active=True, keep=True, context=2, pose=(0, 0, 0)))
    assert eng.step()  # a new trial / map tries again
    eng._thread = None


def test_names_are_masked_for_every_hud_scale_while_it_is_assumed():
    from types import SimpleNamespace

    from deadbymapper.ui.scan.control import ScanControl

    app = SimpleNamespace(
        perception=SimpleNamespace(hud_scale=1.0, settings_note="HUD scale not in the game's settings")
    )
    assert ScanControl(app)._hud_scales() == ()
    app.perception.settings_note = ""
    assert ScanControl(app)._hud_scales() == (1.0,)


def test_the_scan_provider_keeps_no_bridge_alive_and_its_image_owns_its_pixels(qt):  # noqa: F811
    import gc
    import weakref
    from types import SimpleNamespace

    from PySide6.QtCore import QObject, QSize

    from deadbymapper.ui.scan import make_scan_provider
    from deadbymapper.ui.scan.control import ScanControl

    class FakeBridge(QObject):  # holds the control the way AppBridge does
        def __init__(self) -> None:
            super().__init__()
            self.ctl = ScanControl(SimpleNamespace())

    bridge = FakeBridge()
    ctl = bridge.ctl
    provider = make_scan_provider(ctl)
    ref = weakref.ref(bridge)
    del bridge
    gc.collect()
    assert ref() is None  # the provider (owned by the QML engine) does not keep the bridge alive
    frame = sg.ScanFrame(np.full((20, 30, 3), 77, np.uint8), 0.5, 0.5, 0, True)
    ctl.engine = SimpleNamespace(latest=lambda f=frame: (1, f))
    img = provider.requestImage("1", QSize(), QSize())
    frame.rgb[:] = 0
    del frame
    gc.collect()
    assert (img.width(), img.height()) == (30, 20) and img.pixelColor(5, 5).red() == 77  # a deep copy
