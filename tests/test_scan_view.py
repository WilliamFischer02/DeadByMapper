"""Live scan (M17): flat-floor projection, the masks, the floor memory's two-view rule, the engine's gating."""

from __future__ import annotations

import math

import numpy as np
import pytest

from deadbymapper.perception import scan_ground as sg
from deadbymapper.perception.view_scan import ViewCamera
from deadbymapper.ui.scan.engine import ScanEngine, ScanInputs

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
    # paint ONLY the hidden boxes (own character, HUD, names): nothing of that colour may come out
    pic = np.full((H, W, 3), 40, np.uint8)
    hidden = sg.usable_mask(H, W) == 0
    pic[hidden] = (0, 0, 255)
    r = sg.ScanRenderer(CAM)
    for k in range(3):
        fr = r.render(pic, 0.0, 0.0, 0.0, float(k * 2), (400, 250))
        red = (fr.rgb[..., 0] > 200) & (fr.rgb[..., 2] < 60)
        assert not red.any()
    col, ok = r.proj.patch(pic)
    assert not ((col[..., 2] > 200) & ok).any()
    assert not (r.memory.conf_ok & (r.memory.conf[..., 2] > 200)).any()


def test_name_rects_are_blacked_before_anything():
    big = np.full((800, 1280, 3), 90, np.uint8)
    pic = sg.trial_picture(big, ((0.0, 0.3, 0.3, 0.4),))
    assert pic.shape == (360, 640, 3)  # the 16:10 letterbox cut to 16:9
    # the name box sits at client rows 240..560 -> picture rows (240-40)/720*360 .. ; left 30 %
    assert (pic[110:250, :180] == 0).all()
    assert big.min() == 90  # the caller's frame is not changed


def test_a_blob_seen_once_does_not_stay():
    floor = floor_picture(CAM, lambda r, f: np.full((*r.shape, 3), (60, 90, 120), np.uint8))
    blob = floor.copy()
    blob[250:300, 20:200] = (250, 250, 250)  # something bright on the floor, left, near: one view only
    mem = sg.FloorMemory()
    proj = sg.GroundProjector(CAM)
    for t, pic in ((0.0, floor), (0.4, blob), (1.2, floor), (2.5, floor)):
        col, ok = proj.patch(pic)
        mem.update(col, ok, 0.0, 0.0, 35.0 * (round(t) % 2), t)  # looking around: the camera orbits 1.6 m
    assert mem.cells > 30  # (only where the two turned views overlap)
    assert not (mem.conf_ok & (mem.conf[..., 0] > 200)).any()


def test_one_view_alone_is_not_remembered_and_two_close_views_neither():
    floor = floor_picture(CAM, lambda r, f: np.full((*r.shape, 3), (60, 90, 120), np.uint8))
    mem = sg.FloorMemory()
    proj = sg.GroundProjector(CAM)
    col, ok = proj.patch(floor)
    mem.update(col, ok, 0, 0, 0, 0.0)
    mem.update(col, ok, 0, 0, 40, 0.5)  # moved enough, but too soon
    assert mem.cells == 0
    mem.update(col, ok, 0, 0, 0, 3.0)  # late enough, but from the first camera position: no parallax
    assert mem.cells == 0
    mem.update(col, ok, 0, 0, 40, 4.5)  # turned: the camera orbited 1.9 m
    assert mem.cells > 0


def test_memory_follows_the_route_frame():
    # walk about 5 m "up", looking left and right: the floor that was ahead is now behind the player, still in memory
    mem = sg.FloorMemory()
    proj = sg.GroundProjector(CAM)
    for k in range(8):
        py, hd = -0.6 * k, (0.0, 30.0, -30.0)[k % 3]
        col, ok = proj.patch(world_picture(CAM, 0.0, py, hd))
        mem.update(col, ok, 0.0, py, hd, 1.1 * k, CAM.arm_m)
    assert mem.cells > 800
    pc, pok = mem.patch(0.0, -4.2, 0.0)
    # 1 m behind the player (out of the camera's floor) is filled from memory
    r_behind = int(round((sg.PATCH_F_M[1] + 1.0) / sg.CELL_M))
    c_mid = int(round(sg.PATCH_R_M / sg.CELL_M))
    assert pok[r_behind, c_mid - 60 : c_mid + 60].mean() > 0.3  # (straight ahead stays hidden behind the character)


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
        for k in range(4):
            eng.set_inputs(ScanInputs(active=True, keep=True, context=1, pose=(0, -1.2 * k, 0.0)))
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
    t0 = time.perf_counter()
    for k in range(10):
        r.render(pic, 0.1 * k, 0, 3.0 * k, 0.2 * k, size)
    per = (time.perf_counter() - t0) / 10
    assert per < 0.03  # generous for CI; MEASURED numbers are in the report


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


def world_picture(cam, px, py, heading, posts=(), w=W, h=H):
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
    img[on & np.isfinite(tf)] = (200, 200, 200)
    img[~on & np.isfinite(tf)] = (40, 70, 40)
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


def _post_colour_outside_footprint(mem):
    n = sg.MEM_N
    jj, ii = np.meshgrid(np.arange(n), np.arange(n))
    wx = mem.ox + (jj + 0.5) * sg.MEM_CELL_M
    wy = mem.oy + (ii + 0.5) * sg.MEM_CELL_M
    away = np.hypot(wx - POST[0], wy - POST[1]) > POST[2] + 0.3
    red = (mem.conf[..., 2] > 180) & (mem.conf[..., 1] < 80)
    return int((mem.conf_ok & red & away).sum())


def test_parallax_keeps_upright_things_out_of_memory():
    proj = sg.GroundProjector(CAM)
    mem = sg.FloorMemory()
    t = 0.0
    for k in range(8):  # walking past it, looking a little left and right
        hd = (0.0, 15.0, -10.0)[k % 3]
        py = -0.7 * k
        col, ok = proj.patch(world_picture(CAM, 0.0, py, hd, (POST,)))
        mem.update(col, ok, 0.0, py, hd, t, CAM.arm_m)
        t += 1.1
    assert mem.cells > 800  # the floor around the post is remembered
    assert _post_colour_outside_footprint(mem) == 0


def test_a_post_seen_long_from_one_place_is_not_remembered():
    proj = sg.GroundProjector(CAM)
    mem = sg.FloorMemory()
    col, ok = proj.patch(world_picture(CAM, 0.0, 0.0, 0.0, (POST,)))
    for k in range(11):  # 10 s, the camera does not move
        mem.update(col, ok, 0.0, 0.0, 0.0, float(k), CAM.arm_m)
    assert mem.cells == 0


def test_a_confirmed_cell_is_replaced_by_newer_qualifying_views():
    proj = sg.GroundProjector(CAM)
    mem = sg.FloorMemory()
    a = floor_picture(CAM, lambda r, f: np.full((*r.shape, 3), (60, 90, 120), np.uint8))
    b = floor_picture(CAM, lambda r, f: np.full((*r.shape, 3), (200, 40, 40), np.uint8))
    for k, pic in enumerate((a, a, b, b)):
        col, ok = proj.patch(pic)
        mem.update(col, ok, 0.0, 0.0, 35.0 * (k % 2), 1.5 * k, CAM.arm_m)
    sel = mem.conf_ok
    assert sel.sum() > 30 and np.median(mem.conf[sel][:, 0]) > 150


def test_mailbox_peek_does_not_count_as_a_read():
    from deadbymapper.capture.base import FrameMailbox
    from deadbymapper.capture.frame import Frame

    mb = FrameMailbox()
    assert mb.peek() is None
    mb.put(Frame(5, np.zeros((2, 2, 3), np.uint8)))
    assert mb.peek() is not None and mb.peek().ts_ns == 5
    assert mb.reads == 0
    assert mb.latest() is not None and mb.reads == 1
